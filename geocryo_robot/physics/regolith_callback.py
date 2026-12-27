"""
GeoCryo-Dig Regolith Callback Module (Gate 1)
==============================================
Implements:
  1. Conservative terrain elevation tracking (prevents double-mining)
  2. Bucket mass inventory with gravitational/lifting torque
  3. Full 3D external wrench injection interface for Isaac Lab

All state arrays are batched per-environment on CUDA.
"""

import torch
import math
from typing import Tuple, Optional

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geocryo_robot.physics.terramechanics import (
    compute_cutting_force_vectorized,
    compute_drum_external_wrench,
    apply_motor_stall,
    DRUM_RADIUS,
    DRUM_WIDTH,
    MOTOR_STALL_TORQUE,
    LUNAR_G,
)


class TerrainInventory:
    """
    Conservative 1D/2D terrain elevation array per environment.
    Tracks h_terrain(x, y) so the rover cannot repeatedly mine
    already-excavated space.
    """

    def __init__(
        self,
        num_envs: int,
        grid_resolution: float = 0.02,
        x_range: Tuple[float, float] = (-3.0, 4.0),
        y_range: Tuple[float, float] = (-1.0, 1.0),
        initial_elevation: float = 0.0,
        device: str = "cuda:0",
    ):
        self.num_envs = num_envs
        self.res = grid_resolution
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.device = device

        self.nx = int((self.x_max - self.x_min) / self.res) + 1
        self.ny = int((self.y_max - self.y_min) / self.res) + 1

        # Terrain elevation map: [num_envs, nx, ny]
        self.h_terrain = torch.full(
            (num_envs, self.nx, self.ny),
            initial_elevation,
            device=device,
            dtype=torch.float32,
        )

    def reset(self, env_ids: Optional[torch.Tensor] = None, elevation: float = 0.0):
        if env_ids is None:
            self.h_terrain.fill_(elevation)
        else:
            self.h_terrain[env_ids] = elevation

    def _pos_to_idx(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ix = ((x - self.x_min) / self.res).long().clamp(0, self.nx - 1)
        iy = ((y - self.y_min) / self.res).long().clamp(0, self.ny - 1)
        return ix, iy

    def excavate(
        self,
        env_ids: torch.Tensor,
        drum_x: torch.Tensor,
        drum_y: torch.Tensor,
        nominal_cut_depth: torch.Tensor,
        drum_width: float = DRUM_WIDTH,
    ) -> torch.Tensor:
        """
        Attempt to excavate at given positions. Returns the ACTUAL
        available cut depth (may be less than nominal if terrain is
        already excavated).

        Updates h_terrain by decrementing the elevation at the excavation
        footprint.

        Args:
            env_ids: [B] environment indices
            drum_x: [B] x positions of drum contact
            drum_y: [B] y positions of drum contact
            nominal_cut_depth: [B] desired cut depth (m)
            drum_width: Width of the drum (m)

        Returns:
            actual_depth: [B] actual available depth (m)
        """
        ix, iy = self._pos_to_idx(drum_x, drum_y)

        half_w_cells = max(1, int((drum_width / 2.0) / self.res))

        # Current terrain elevation at drum center
        current_h = self.h_terrain[env_ids, ix, iy]

        # Actual available depth: how much unexcavated soil remains
        # h_terrain starts at 0; excavation drives it negative.
        # nominal_cut_depth is positive (desired depth below original surface).
        # actual_depth = min(nominal_cut_depth, nominal_cut_depth + current_h)
        # but current_h is 0 initially and goes negative, so:
        # available = nominal_cut_depth + current_h (current_h <= 0)
        actual_depth = torch.clamp(nominal_cut_depth + current_h, min=0.0)

        # Update terrain elevation
        for dy in range(-half_w_cells, half_w_cells + 1):
            iy_offset = (iy + dy).clamp(0, self.ny - 1)
            self.h_terrain[env_ids, ix, iy_offset] -= actual_depth

        return actual_depth


class BucketMassInventory:
    """
    Tracks mass inventory in each bucket drum.
    dM_i/dt = M_capture_i - M_spill_i, clamped to [0, M_max]
    Includes gravitational/lifting torque of retained regolith.
    """

    def __init__(
        self,
        num_envs: int,
        num_drums: int = 2,
        max_capacity_kg: float = 5.0,
        drum_radius: float = DRUM_RADIUS,
        gravity: float = LUNAR_G,
        device: str = "cuda:0",
    ):
        self.num_envs = num_envs
        self.num_drums = num_drums
        self.max_cap = max_capacity_kg
        self.drum_radius = drum_radius
        self.gravity = gravity
        self.device = device

        self.mass = torch.zeros(num_envs, num_drums, device=device)

    def reset(self, env_ids: Optional[torch.Tensor] = None):
        if env_ids is None:
            self.mass.zero_()
        else:
            self.mass[env_ids] = 0.0

    def update(
        self,
        capture_rate: torch.Tensor,
        spill_rate: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """
        Update bucket mass with capture and spill rates.
        Returns updated mass [num_envs, num_drums] (kg).
        """
        dm = (capture_rate - spill_rate) * dt
        self.mass = torch.clamp(self.mass + dm, min=0.0, max=self.max_cap)
        return self.mass

    def get_lifting_torque(self, drum_omega: torch.Tensor) -> torch.Tensor:
        """
        Compute gravitational/lifting torque from retained regolith.
        Average offset factor for uniformly distributed mass in drum = 2/pi.
        Returns lifting_torque: [num_envs, num_drums] (N*m).
        """
        avg_offset = 2.0 / math.pi
        tau = self.mass * self.gravity * self.drum_radius * avg_offset
        tau = tau * torch.sign(drum_omega)
        return tau


class RegolithCallback:
    """
    Main callback orchestrator for Gate 1.
    Ties together terrain inventory, bucket mass, cutting forces,
    stall limiter, and 3D wrench computation.
    """

    def __init__(
        self,
        num_envs: int,
        num_drums: int = 2,
        gravity: float = LUNAR_G,
        device: str = "cuda:0",
        alpha_deg: float = 60.0,
        delta_deg: float = 20.0,
        phi_deg: float = 38.0,
        default_cohesion: float = 1000.0,
        default_density: float = 1600.0,
    ):
        self.num_envs = num_envs
        self.num_drums = num_drums
        self.gravity = gravity
        self.device = device

        self.alpha_deg = alpha_deg
        self.delta_deg = delta_deg
        self.phi_deg = phi_deg

        self.terrain = TerrainInventory(num_envs, device=device)
        self.bucket = BucketMassInventory(
            num_envs, num_drums, gravity=gravity, device=device,
        )

        self.cohesion = torch.full(
            (num_envs, num_drums), default_cohesion, device=device,
        )
        self.bulk_density = torch.full(
            (num_envs, num_drums), default_density, device=device,
        )

    def reset(self, env_ids: Optional[torch.Tensor] = None):
        self.terrain.reset(env_ids)
        self.bucket.reset(env_ids)

    def step(
        self,
        drum_x: torch.Tensor,
        drum_y: torch.Tensor,
        nominal_cut_depth: torch.Tensor,
        commanded_omega: torch.Tensor,
        drum_pos_local: torch.Tensor,
        chassis_com: torch.Tensor,
        cohesion: Optional[torch.Tensor] = None,
        bulk_density: Optional[torch.Tensor] = None,
        dt: float = 1.0 / 60.0,
    ) -> dict:
        """
        Full physics step: terrain check -> cutting force -> stall ->
        bucket inventory -> 3D wrench.
        """
        if cohesion is not None:
            self.cohesion = cohesion
        if bulk_density is not None:
            self.bulk_density = bulk_density

        env_ids = torch.arange(self.num_envs, device=self.device)

        actual_depths = []
        for d_idx in range(self.num_drums):
            ad = self.terrain.excavate(
                env_ids, drum_x[:, d_idx], drum_y[:, d_idx],
                nominal_cut_depth[:, d_idx],
            )
            actual_depths.append(ad)
        actual_depth = torch.stack(actual_depths, dim=1)

        P_min, F_x, F_z, beta_star = compute_cutting_force_vectorized(
            alpha_deg=self.alpha_deg,
            delta_deg=self.delta_deg,
            phi_deg=self.phi_deg,
            cohesion=self.cohesion,
            bulk_density=self.bulk_density,
            cut_depth=actual_depth,
            gravity=self.gravity,
        )

        cutting_torque = P_min * DRUM_RADIUS
        lifting_torque = self.bucket.get_lifting_torque(commanded_omega)
        total_resistance = cutting_torque + lifting_torque.abs()

        actual_omega, stalled = apply_motor_stall(total_resistance, commanded_omega)

        is_cutting = (actual_depth > 1e-4) & (~stalled)
        sweep_volume = (
            actual_depth * DRUM_WIDTH
            * (actual_omega.abs() * DRUM_RADIUS * dt)
        )
        capture_rate = torch.where(
            is_cutting,
            sweep_volume * self.bulk_density / dt,
            torch.zeros_like(sweep_volume),
        )
        spill_rate = 0.02 * self.bucket.mass * actual_omega.abs()
        self.bucket.update(capture_rate, spill_rate, dt)

        force_3d, torque_3d = compute_drum_external_wrench(
            F_x, F_z, actual_omega, drum_pos_local, chassis_com,
        )

        return {
            "actual_depth": actual_depth,
            "P_min": P_min,
            "F_x": F_x,
            "F_z": F_z,
            "beta_star": beta_star,
            "cutting_torque": cutting_torque,
            "total_resistance": total_resistance,
            "actual_omega": actual_omega,
            "stalled": stalled,
            "bucket_mass": self.bucket.mass.clone(),
            "force_3d": force_3d,
            "torque_3d": torque_3d,
        }
