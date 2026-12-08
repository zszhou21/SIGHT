import math
import torch
import torch.nn.functional as F


class SIGHT:
    def __init__(
        self, model, device, num_classes, eta_mu=0.005, omega_mu=0.01,
        beta=1.0, eta_h=0.05, tau=0.05, eps=1e-8
    ):
        self.model = model
        self.device = device
        self.K = num_classes
        self.eta_mu = eta_mu
        self.omega_mu = omega_mu
        self.beta = beta
        self.eta_h = eta_h
        self.tau = tau
        self.eps = eps

        # Match the default prototype and anchor initialization in the runner.
        with torch.no_grad():
            W = model.classifier.weight.to(device)
            self.mu_source = F.normalize(W - W.mean(dim=0, keepdim=True), p=2, dim=1)
            self.mu = self.mu_source.clone()
        self.h = torch.ones(self.K, device=device) / self.K
        self.q_prev = None

    @torch.no_grad()
    def step(self, x):
        self.model.eval()

        z = self.model.encode(x)
        logits = self.model.classifier(z)
        z_vec = z[0]
        p = F.softmax(logits[0], dim=0)

        if self.q_prev is None:
            q = p.clone()
        else:
            z_expected = self.mu.T @ self.q_prev
            rho = F.cosine_similarity(
                z_vec.unsqueeze(0), z_expected.unsqueeze(0), dim=1
            ).item()
            lam = 1.0 - math.exp(-self.beta * (1.0 - rho) ** 2)

            delta_z_obs = z_vec - z_expected
            delta_mu = self.mu - z_expected.unsqueeze(0)
            cos_sim = F.cosine_similarity(delta_z_obs.unsqueeze(0), delta_mu, dim=1)
            A_t = F.softmax(cos_sim / self.tau, dim=0)

            pi_fb = A_t * torch.sqrt(self.h)
            pi_fb = pi_fb / pi_fb.sum().clamp(min=self.eps)

            pi = (1.0 - lam) * self.q_prev + lam * pi_fb
            pi = pi.clamp(min=self.eps)

            q = p * pi
            q = q / q.sum().clamp(min=self.eps)

        self.h = (1.0 - self.eta_h) * self.h + self.eta_h * q

        for k in range(self.K):
            updated = (1.0 - self.eta_mu * q[k]) * self.mu[k] + self.eta_mu * q[k] * z_vec
            updated = (1.0 - self.omega_mu) * updated + self.omega_mu * self.mu_source[k]
            self.mu[k] = F.normalize(updated, p=2, dim=0)

        self.q_prev = q.clone()
        return q.unsqueeze(0)
