import math
from contextlib import nullcontext
import torch
from torch import nn

class Diffusion(nn.Module):
    def __init__(self, timesteps=1000, prediction_type='epsilon'):
        super().__init__()
        if timesteps < 2:
            raise ValueError('Need at least two noise levels')
        s = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
        abar = torch.cos((s / timesteps + 0.008) / 1.008 * math.pi / 2).square()
        abar = abar / abar[0]
        beta = (1 - abar[1:] / abar[:-1]).clamp(1e-8, 0.999)
        self.register_buffer('alpha_bar', (1-beta).cumprod(0).float())
        self.timesteps = timesteps
        if prediction_type not in {'epsilon', 'clean', 'deterministic'}:
            raise ValueError('Unknown prediction type')
        self.prediction_type = prediction_type

    def add_noise(self, clean, t, noise):
        a = self.alpha_bar[t][:, None, None]
        return a.sqrt() * clean + (1-a).sqrt() * noise

    def clean_estimate(self, noisy, t, prediction):
        if self.prediction_type != 'epsilon':
            return prediction
        a = self.alpha_bar[t][:, None, None]
        return (noisy - (1-a).sqrt() * prediction) / a.sqrt()

    def differentiable_sample(self,model,batch,steps=12,seed=0,grad_steps=3,clip=1.1):
        """Same DDIM path as sample, truncated gradients only in its last K steps."""
        if self.prediction_type!='clean':raise ValueError('v4 rollout requires clean prediction')
        if not 1<=grad_steps<=steps<=self.timesteps or steps<2:raise ValueError('Invalid rollout steps')
        previous=model.training;model.eval()
        try:
            rng=torch.Generator(device=batch['geo'].device).manual_seed(seed)
            x=torch.randn(batch['geo'].shape,device=batch['geo'].device,generator=rng)*batch['valid'][...,None]
            times=torch.linspace(self.timesteps-1,0,steps,device=x.device).round().long()
            condition=None
            for i,time in enumerate(times):
                differentiable=i>=steps-grad_steps
                with nullcontext() if differentiable else torch.no_grad():
                    if i==0 or i==steps-grad_steps:condition=model.encode(batch)
                    clean=model(x,time.expand(x.shape[0]),batch,condition=condition)
                    if clip is not None:clean=clean.clamp(-clip,clip)
                    a=self.alpha_bar[time];eps=(x-a.sqrt()*clean)/(1-a).sqrt()
                    prev=self.alpha_bar[times[i+1]] if i+1<len(times) else x.new_tensor(1.)
                    x=(prev.sqrt()*clean+(1-prev).sqrt()*eps)*batch['valid'][...,None]
            return x
        finally:model.train(previous)

    @torch.no_grad()
    def sample(self, model, batch, steps=50, seed=0, clip=1.1):
        if not 2 <= steps <= self.timesteps:
            raise ValueError('Sampling steps must be between 2 and training timesteps')
        was_training = model.training
        model.eval()
        try:
            gen = torch.Generator(device=batch['geo'].device).manual_seed(seed)
            x = torch.randn(batch['geo'].shape, device=batch['geo'].device, generator=gen)
            x = x * batch['valid'][..., None]
            condition = model.encode(batch)
            if self.prediction_type == 'deterministic':
                result = model(batch['geo'], torch.zeros(x.shape[0], dtype=torch.long, device=x.device), batch, condition=condition)
                return result * batch['valid'][..., None]
            times = torch.linspace(self.timesteps-1, 0, steps, device=x.device).round().long()
            for i, time in enumerate(times):
                t = time.expand(x.shape[0])
                eps = model(x, t, batch, condition=condition)
                a = self.alpha_bar[time]
                clean = self.clean_estimate(x, t, eps)
                if clip is not None:
                    clean = clean.clamp(-clip, clip)
                if clip is not None or self.prediction_type == 'clean':
                    # Convert clean predictions to the matching DDIM noise estimate.
                    eps = (x-a.sqrt()*clean) / (1-a).sqrt()
                prev = self.alpha_bar[times[i+1]] if i+1 < len(times) else x.new_tensor(1.)
                x = (prev.sqrt()*clean + (1-prev).sqrt()*eps) * batch['valid'][..., None]
            return x
        finally:
            model.train(was_training)
