"""Projected local fits with path-average or rain-attenuation residuals."""

import numpy as np
import torch
from torch.nn import functional as F

from ._numerics import (
    ANCHOR_HALO,
    ANCHOR_SIDE,
    LIMITS,
    PHYSICAL_HALO,
    PHYSICAL_SIDE,
    Q_SD_MM_H,
    SIDE,
    BilinearTransport,
    apply_separable,
    crop,
    device_csr,
    gains,
    gaussian_kernel,
    initial_fields,
    node_grid,
    sample_roi,
    warp_grid,
)

# The two nonzero displacement starts use a previous fit to simulated link
# data (128 training scenes, 24 validation scenes) and its reverse. Motion
# and log gain are re-estimated for each window.
MOTION_STARTS_PER_5MIN = (
    (0.0, 0.0, 0.0),
    (0.2140504879319293, 0.3356626722959981, 0.0),
    (-0.2140504879319293, -0.3356626722959981, 0.0),
)
STATIONARY_STARTS_PER_5MIN = ((0.0, 0.0, -0.06), (0.0, 0.0, 0.0), (0.0, 0.0, 0.06))


class _PathAverage:
    """Linear counterpart of the compiled attenuation readout."""

    def __init__(self, H, device):
        self.H, self.HT = device_csr(H, device), device_csr(H.T, device)

    def predict(self, flat):
        return (self.H @ flat.T).T

    def vjp(self, flat, score):
        return (self.HT @ score.T).T


def _state_block(latent, step, count, gradient, nonlinear):
    """One accelerated block. Keep extrapolates in the power law's domain."""
    previous = momentum = latent
    factor = 1.0
    for _ in range(count):
        updated = (momentum - step * gradient(momentum)).clamp_min_(0.0)
        next_factor = (1 + (1 + 4 * factor**2) ** 0.5) / 2
        momentum = updated + ((factor - 1) / next_factor) * (updated - previous)
        if nonlinear:
            momentum.clamp_min_(0.0)
        previous, factor = updated, next_factor
    return previous


class AnchorSolver:
    def __init__(
        self,
        H,
        readings,
        scales,
        norm_squared,
        device,
        *,
        stationary=False,
        readout=None,
        initial_rates=None,
    ):
        self.nonlinear = readout is not None
        self.readout = readout if self.nonlinear else _PathAverage(H, device)
        self.y = torch.as_tensor(readings, device=device, dtype=torch.float64)
        self.scales = self.y.new_tensor(scales)
        self.device = device
        self.halo, self.side, self.dim = ANCHOR_HALO, ANCHOR_SIDE, 3
        self.stationary = stationary
        self.denom = readings.shape[1] * readings.shape[2]
        self.times = torch.arange(-3, 1, device=device, dtype=self.y.dtype)
        self.grid = node_grid(self.side, device=device, dtype=self.y.dtype)
        self.roi = self.grid[self.halo : self.halo + SIDE, self.halo : self.halo + SIDE]
        self.kernel = gaussian_kernel(self.side, device=device)
        bound = float(self.kernel.sum(dim=0).max().square())
        self.curvature = 2 * norm_squared * bound / self.denom
        rates = readings if initial_rates is None else initial_rates
        initial = initial_fields(H, rates[:, -1:].copy())[:, -1].reshape(-1, SIDE, SIDE)
        latent = torch.as_tensor(initial, device=device, dtype=self.y.dtype).clamp_min_(0)
        self.z0 = F.pad(latent, (self.halo,) * 4)
        self.limit = self.y.new_tensor(LIMITS)
        self.diff_step = self.limit * 0.001
        self.trust = self.limit * 0.25

    def _central(self, fields, motion, grid):
        return sample_roi(fields, motion, self.times, self.roi, grid=grid).reshape(-1, SIDE**2)

    def readings(self, fields, motion, grid=None):
        return self.readout.predict(self._central(fields, motion, grid)).reshape_as(self.y)

    def loss(self, fields, motion, grid=None):
        residual = (self.readings(fields, motion, grid) - self.y) / self.scales
        return residual.square().mean(dim=(1, 2))

    def state_gradient(self, latent, motion, grids):
        forward, reverse = grids
        fields = apply_separable(latent, self.kernel)
        center = self._central(fields, motion, forward)
        residual = self.readout.predict(center).reshape_as(self.y) - self.y
        score = (residual / self.scales) / self.scales
        adjoint = self.readout.vjp(center, score.reshape(-1, self.y.shape[-1]))
        adjoint = adjoint.reshape(*self.y.shape[:2], SIDE, SIDE)
        adjoint *= gains(motion, self.times)[:, :, None, None]
        adjoint = F.pad(adjoint, (self.halo,) * 4).reshape(-1, 1, self.side, self.side)
        adjoint = F.grid_sample(
            adjoint, reverse, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        adjoint = adjoint.reshape(*self.y.shape[:2], self.side, self.side).sum(dim=1)
        return apply_separable(adjoint, self.kernel.T) * (2 / self.denom)

    def grids(self, motion):
        forward = warp_grid(self.roi, motion, self.times, self.side)
        reverse = warp_grid(self.grid, -motion, self.times, self.side).reshape(
            -1, self.side, self.side, 2
        )
        return forward, reverse

    def update_gain(self, fields, motion, current):
        prediction = self.readings(fields, motion)
        residual = ((prediction - self.y) / self.scales).flatten(1)
        # Attenuation scales as exp(time * gain * exponent) for each link.
        slope = prediction * self.readout.b if self.nonlinear else prediction
        derivative = (slope * self.times[None, :, None] / self.scales).flatten(1)
        limit = self.limit[2]
        scaled = derivative * limit
        normal = scaled.square().sum(dim=1)
        damping = 0.005 * normal + 1e-10
        direction = -(scaled * residual).sum(dim=1) / (normal + damping) * limit
        direction = direction.clamp(-self.trust[2], self.trust[2])
        found = torch.zeros(len(motion), dtype=torch.bool, device=self.device)
        best = motion
        for backtrack in range(5):
            proposed = torch.zeros_like(motion)
            proposed[:, 2] = (motion[:, 2] + 2.0**-backtrack * direction).clamp(-limit, limit)
            value = self.loss(fields, proposed)
            accepted = ~found & (value < current)
            best = torch.where(accepted[:, None], proposed, best)
            current = torch.where(accepted, value, current)
            found |= accepted
        return best, current

    def update_motion(self, fields, motion, current):
        if self.stationary:
            return self.update_gain(fields, motion, current)
        residual = ((self.readings(fields, motion) - self.y) / self.scales).flatten(1)
        columns = []
        for axis in range(self.dim):
            lower, upper = motion.clone(), motion.clone()
            lower[:, axis] = (lower[:, axis] - self.diff_step[axis]).clamp(min=-self.limit[axis])
            upper[:, axis] = (upper[:, axis] + self.diff_step[axis]).clamp(max=self.limit[axis])
            change = (self.readings(fields, upper) - self.readings(fields, lower)) / self.scales
            slope = change.flatten(1) / (upper[:, axis : axis + 1] - lower[:, axis : axis + 1])
            columns.append(slope * self.limit[axis])
        derivative = torch.stack(columns, dim=-1)
        transposed = derivative.transpose(1, 2)
        normal = (transposed @ derivative).cpu().numpy()
        rhs = -(transposed @ residual[..., None]).cpu().numpy()
        damping = 0.005 * np.trace(normal, axis1=1, axis2=2) / self.dim + 1e-10
        normal += damping[:, None, None] * np.eye(self.dim)
        direction = (
            torch.as_tensor(np.linalg.solve(normal, rhs)[..., 0], device=self.device) * self.limit
        )
        direction = direction.clamp(-self.trust, self.trust)
        found = torch.zeros(len(motion), dtype=torch.bool, device=self.device)
        best = motion
        for backtrack in range(5):
            proposal = (motion + 2.0**-backtrack * direction).clamp(-self.limit, self.limit)
            value = self.loss(fields, proposal)
            accept = ~found & (value < current)
            best = torch.where(accept[:, None], proposal, best)
            current = torch.where(accept, value, current)
            found |= accept
        return best, current

    def fit(self, initial, steps, *, block):
        latent = self.z0.clone()
        motion = torch.as_tensor(
            np.broadcast_to(initial, (len(latent), self.dim)).copy(),
            device=self.device,
            dtype=latent.dtype,
        )
        fields = apply_separable(latent, self.kernel)
        current = self.loss(fields, motion)
        trace = [current.cpu().numpy()]
        multiplier = torch.ones_like(latent[:, :1, :1])
        for offset in range(0, steps, block):
            grids = self.grids(motion)
            gain_sum = gains(motion, self.times).square().sum(dim=1)
            step = (1 / (self.curvature * gain_sum))[:, None, None]
            previous = _state_block(
                latent,
                step * multiplier,
                min(block, steps - offset),
                lambda z, motion=motion, grids=grids: self.state_gradient(z, motion, grids),
                self.nonlinear,
            )
            proposed_fields = apply_separable(previous, self.kernel)
            value = self.loss(proposed_fields, motion, grids[0])
            accept = value <= current
            if self.nonlinear:
                # The unit-rain scale is only a step estimate for nonlinear data.
                multiplier = torch.where(accept[:, None, None], multiplier, multiplier * 0.5)
            latent = torch.where(accept[:, None, None], previous, latent)
            fields = torch.where(accept[:, None, None], proposed_fields, fields)
            current = torch.where(accept, value, current)
            motion, current = self.update_motion(fields, motion, current)
            trace.append(current.cpu().numpy())
        return dict(
            motion=motion.cpu().numpy(),
            latent=latent.cpu().numpy(),
            loss_trace=np.stack(trace, axis=1),
        )


class PhysicalSolver:
    def __init__(self, H, readings, scales, norm_squared, device, *, readout=None):
        self.nonlinear = readout is not None
        self.readout = readout if self.nonlinear else _PathAverage(H, device)
        self.y = torch.as_tensor(readings, device=device, dtype=torch.float64)
        self.scales = self.y.new_tensor(scales)
        self.device = device
        self.denom = readings.shape[1] * readings.shape[2]
        self.q2 = Q_SD_MM_H**2
        self.kernel = gaussian_kernel(PHYSICAL_SIDE, device=device)
        self.s_norm_squared_bound = float(self.kernel.sum(dim=0).max().square())
        self.h_norm_squared = norm_squared
        self.transport = BilinearTransport(PHYSICAL_SIDE, device)

    def objective(self, latent, motion, *, gradient=False, plan=None):
        if plan is None:
            plan = self.transport.plan(motion)
        fields = apply_separable(latent, self.kernel)
        center = crop(fields).reshape(-1, SIDE**2)
        residual = self.readout.predict(center).reshape_as(self.y) - self.y
        defect = fields[:, 1:] - self.transport.apply(fields[:, :-1], plan)
        if not gradient:
            observation = (residual / self.scales).square().mean(dim=(1, 2))
            process = defect.square().sum(dim=(1, 2, 3)) / (self.q2 * self.denom)
            return observation, process
        score = (residual / self.scales) / self.scales
        center = self.readout.vjp(center, score.reshape(-1, self.y.shape[-1]))
        center = center.reshape(*self.y.shape[:2], SIDE, SIDE) * 2
        gradient_fields = F.pad(center, (PHYSICAL_HALO,) * 4)
        scaled_defect = defect * (2 / self.q2)
        gradient_fields[:, 1:] += scaled_defect
        gradient_fields[:, :-1] -= self.transport.apply(scaled_defect, plan, adjoint=True)
        return apply_separable(gradient_fields / self.denom, self.kernel.T)

    def state_step(self, motion):
        gain = motion[:, 2:3].exp()
        curvature = self.h_norm_squared + (1 + gain.sum(dim=1)).square() / self.q2
        return (self.denom / (2 * self.s_norm_squared_bound * curvature))[:, None, None, None]

    def fit(self, motion, warm_latent, steps, *, block):
        latent = torch.as_tensor(warm_latent, device=self.device, dtype=torch.float64).clone()
        motion = (
            torch.as_tensor(motion, device=self.device, dtype=latent.dtype)
            .expand(len(latent), 3)
            .clone()
        )
        plan = self.transport.plan(motion)
        observation, process = self.objective(latent, motion, plan=plan)
        initial_parts = torch.stack((observation, process), dim=-1)
        trace = [observation + process]
        step = self.state_step(motion)
        for offset in range(0, steps, block):
            previous = _state_block(
                latent,
                step,
                min(block, steps - offset),
                lambda z: self.objective(z, motion, gradient=True, plan=plan),
                self.nonlinear,
            )
            proposed_observation, proposed_process = self.objective(previous, motion, plan=plan)
            accept = proposed_observation + proposed_process <= observation + process
            if self.nonlinear:
                step = torch.where(accept[:, None, None, None], step, step * 0.5)
            latent = torch.where(accept[:, None, None, None], previous, latent)
            observation = torch.where(accept, proposed_observation, observation)
            process = torch.where(accept, proposed_process, process)
            trace.append(observation + process)
        fields = apply_separable(latent, self.kernel)
        gradient = self.objective(latent, motion, gradient=True)
        residual = torch.where((latent == 0) & (gradient > 0), 0.0, gradient)
        parts = torch.stack((initial_parts, torch.stack((observation, process), dim=-1)), dim=1)
        return dict(
            fields=fields.flatten(-2).cpu().numpy(),
            latent=latent.flatten(-2).cpu().numpy(),
            loss_trace=torch.stack(trace, dim=1).cpu().numpy(),
            objective_parts=parts.cpu().numpy(),
            projected_state_gradient_rms=residual.square().mean(dim=(1, 2, 3)).sqrt().cpu().numpy(),
        )


class SpatialSolver:
    def __init__(
        self, H, readings, scales, norm_squared, device, *, readout=None, initial_rates=None
    ):
        self.nonlinear = readout is not None
        self.readout = readout if self.nonlinear else _PathAverage(H, device)
        self.y = torch.as_tensor(readings, device=device, dtype=torch.float64)
        self.scales = self.y.new_tensor(scales)
        self.denom = readings.shape[1]
        self.kernel = gaussian_kernel(PHYSICAL_SIDE, device=device)
        rates = readings if initial_rates is None else initial_rates
        initial = initial_fields(H, rates[:, None]).reshape(-1, SIDE, SIDE)
        self.z0 = F.pad(torch.as_tensor(initial, device=device).clamp_min_(0), (PHYSICAL_HALO,) * 4)
        bound = float(self.kernel.sum(dim=0).max().square())
        # Keep the original weighted-bound arithmetic for finite-solver parity.
        self.step = self.denom / (2 * bound * (norm_squared * 0.20**2) / 0.20**2)

    def physical_crop(self, latent):
        return crop(apply_separable(latent, self.kernel)).reshape(-1, SIDE**2)

    def objective(self, latent, *, gradient=False):
        center = self.physical_crop(latent)
        residual = self.readout.predict(center) - self.y
        if not gradient:
            return (residual / self.scales).square().mean(dim=1)
        score = (residual / self.scales) / self.scales
        adjoint = self.readout.vjp(center, score).reshape(-1, SIDE, SIDE) * 2
        padded = F.pad(adjoint, (PHYSICAL_HALO,) * 4)
        return apply_separable(padded / self.denom, self.kernel.T)

    def fit(self, steps, *, block):
        latent = self.z0
        loss = self.objective(latent)
        trace = [loss]
        step = self.step
        for offset in range(0, steps, block):
            previous = _state_block(
                latent,
                step,
                min(block, steps - offset),
                lambda z: self.objective(z, gradient=True),
                self.nonlinear,
            )
            proposal = self.objective(previous)
            accept = proposal <= loss
            if self.nonlinear:
                step = torch.where(accept[:, None, None], step, step * 0.5)
            latent = torch.where(accept[:, None, None], previous, latent)
            loss = torch.where(accept, proposal, loss)
            trace.append(loss)
        gradient = self.objective(latent, gradient=True)
        residual = torch.where((latent == 0) & (gradient > 0), 0.0, gradient)
        return dict(
            fields=apply_separable(latent, self.kernel).flatten(1).cpu().numpy(),
            latent=latent.flatten(1).cpu().numpy(),
            loss_trace=torch.stack(trace, dim=1).cpu().numpy(),
            projected_state_gradient_rms=residual.square().mean(dim=(1, 2)).sqrt().cpu().numpy(),
        )
