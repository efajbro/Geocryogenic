import torch
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

from geocryo_robot.physics.terramechanics import (
    compute_cutting_force_vectorized,
    DRUM_RADIUS,
    DRUM_WIDTH,
    LUNAR_G,
)

def test_dim_fisher():
    theta_nom = torch.tensor([2000.0, 38.0, 0.05], device=DEVICE)  # [c_Pa, phi_deg, w_i]
    psi_nom = torch.tensor([1600.0, 1e-3, 0.85], device=DEVICE)     # [rho_b, k_eff, eta]

    sigma_obs = torch.tensor([2.0, 5.0, 0.5], device=DEVICE) # [tau_Nm, Fz_N, delta_T_K]

    # Prior uncertainties on nuisance parameters (relative std: 10% rho, 25% k, 10% eta)
    sigma_psi_rel = torch.tensor([0.10, 0.25, 0.10], device=DEVICE)
    W_psi_prior = torch.diag(1.0 / sigma_psi_rel**2)

    def forward_model(theta, psi, cut_depth=0.03, omega=12.0):
        c, phi, w_i = theta[0], theta[1], theta[2]
        rho, k_eff, eta = psi[0], psi[1], psi[2]

        c_eff = c * (1.0 + 15.0 * w_i)

        c_t = c_eff.unsqueeze(0).unsqueeze(0)
        rho_t = rho.unsqueeze(0).unsqueeze(0)
        d_t = torch.tensor([[cut_depth]], device=DEVICE)

        P, Fx, Fz, _ = compute_cutting_force_vectorized(
            60.0, 20.0, float(phi.item()), c_t, rho_t, d_t,
            gravity=LUNAR_G, device=DEVICE,
        )
        torque = P[0, 0] * DRUM_RADIUS
        fz = Fz[0, 0]

        A_contact = 0.08
        q_flux = eta * torch.clamp(torque, max=150.0) * omega / A_contact
        c_p = 800.0 + 1500.0 * w_i
        k_soil = k_eff * (1.0 + 20.0 * w_i)
        gamma_thermal = torch.sqrt(torch.clamp(k_soil * rho * c_p, min=1e-6))
        t_contact = 0.15 # seconds
        delta_T = 2.0 * q_flux * math.sqrt(t_contact / math.pi) / gamma_thermal

        return torch.stack([torque, fz, delta_T])

    eps = 1e-4

    def get_joint_jacobian(cut_depth, omega=12.0):
        S = torch.zeros(3, 6, device=DEVICE)
        for j in range(3):
            th_plus = theta_nom.clone()
            th_minus = theta_nom.clone()
            th_plus[j] *= (1.0 + eps)
            th_minus[j] *= (1.0 - eps)
            y_plus = forward_model(th_plus, psi_nom, cut_depth, omega)
            y_minus = forward_model(th_minus, psi_nom, cut_depth, omega)
            S[:, j] = (y_plus - y_minus) / (2.0 * eps * sigma_obs)

        for k in range(3):
            ps_plus = psi_nom.clone()
            ps_minus = psi_nom.clone()
            ps_plus[k] *= (1.0 + eps)
            ps_minus[k] *= (1.0 - eps)
            y_plus = forward_model(theta_nom, ps_plus, cut_depth, omega)
            y_minus = forward_model(theta_nom, ps_minus, cut_depth, omega)
            S[:, 3 + k] = (y_plus - y_minus) / (2.0 * eps * sigma_obs)

        return S

    # 1. Single depth (steady cut, 30mm, 12 rad/s)
    S_single = get_joint_jacobian(0.030, 12.0)
    I_tt_s = S_single[:, :3].T @ S_single[:, :3]
    I_tp_s = S_single[:, :3].T @ S_single[:, 3:]
    I_pp_s = S_single[:, 3:].T @ S_single[:, 3:] + W_psi_prior
    I_eff_s = I_tt_s - I_tp_s @ torch.linalg.inv(I_pp_s) @ I_tp_s.T
    eig_s = torch.linalg.eigvalsh(I_eff_s).sort(descending=True)[0]
    cond_s = (eig_s[0] / torch.clamp(eig_s[-1], min=1e-12)).item()
    crlb_s = torch.sqrt(torch.diag(torch.linalg.inv(I_eff_s))) * theta_nom

    # 2. Multi-depth + thermal-pulse probing excitation (4 distinct operating regimes)
    S_list = []
    for d, om in [(0.015, 8.0), (0.035, 14.0), (0.055, 20.0), (0.025, 24.0)]:
        S_list.append(get_joint_jacobian(d, omega=om))
    S_multi = torch.cat(S_list, dim=0)

    I_tt_m = S_multi[:, :3].T @ S_multi[:, :3]
    I_tp_m = S_multi[:, :3].T @ S_multi[:, 3:]
    I_pp_m = S_multi[:, 3:].T @ S_multi[:, 3:] + W_psi_prior
    I_eff_m = I_tt_m - I_tp_m @ torch.linalg.inv(I_pp_m) @ I_tp_m.T
    eig_m = torch.linalg.eigvalsh(I_eff_m).sort(descending=True)[0]
    cond_m = (eig_m[0] / torch.clamp(eig_m[-1], min=1e-12)).item()
    crlb_m = torch.sqrt(torch.diag(torch.linalg.inv(I_eff_m))) * theta_nom

    print("=" * 72)
    print("  DIMENSIONLESS FISHER INFORMATION & CRLB ANALYSIS")
    print("=" * 72)
    print(f"Single-Depth (d=30mm, omega=12 rad/s):")
    print(f"  Eigenvalues: {eig_s.tolist()}")
    print(f"  Dimensionless Condition Number: {cond_s:.2f}")
    print(f"  CRLB: c = {crlb_s[0].item():.2f} Pa ({(crlb_s[0]/theta_nom[0]).item()*100:.2f}%)")
    print(f"        phi = {crlb_s[1].item():.2f} deg ({(crlb_s[1]/theta_nom[1]).item()*100:.2f}%)")
    print(f"        w_i = {crlb_s[2].item()*100:.3f}% ({(crlb_s[2]/theta_nom[2]).item()*100:.2f}%)")

    print(f"\nMulti-Depth + Controlled Thermal Pulse Probing:")
    print(f"  Eigenvalues: {eig_m.tolist()}")
    print(f"  Dimensionless Condition Number: {cond_m:.2f}")
    print(f"  CRLB: c = {crlb_m[0].item():.2f} Pa ({(crlb_m[0]/theta_nom[0]).item()*100:.2f}%)")
    print(f"        phi = {crlb_m[1].item():.2f} deg ({(crlb_m[1]/theta_nom[1]).item()*100:.2f}%)")
    print(f"        w_i = {crlb_m[2].item()*100:.3f}% ({(crlb_m[2]/theta_nom[2]).item()*100:.2f}%)")
    print("=" * 72)

if __name__ == "__main__":
    test_dim_fisher()
