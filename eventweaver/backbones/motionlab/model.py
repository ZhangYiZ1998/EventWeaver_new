"""Release MotionLab joint-attention core on framewise whole-body 141D features.

The vendored denoiser is unchanged. Only feature width, conditioning,
masked flow loss, and the current project's sampling interface live here.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import torch
from torch import nn
from rfmotion.models.architectures.rfmotion_denoiser_4path import RFMotionDenoiser


@dataclass
class MotionLabConfig:
    motion_dim: int = 141
    width: int = 512
    num_layers: int = 9
    num_heads: int = 8
    text_dim: int = 768
    cond_mask_prob: float = 0.1
    sampling_timesteps: int = 50
    time_scale: float = 1000.0
    rope_cache: bool = False


class MotionLabModel(nn.Module):
    def __init__(self,cfg=None):
        super().__init__();self.cfg=cfg or MotionLabConfig();c=self.cfg
        if c.motion_dim!=141:raise ValueError('This baseline uses framewise whole-body 141D features')
        self.denoiser=RFMotionDenoiser(ablation=SimpleNamespace(VAE=False),nfeats=c.motion_dim,
                                     token_dim=c.width,num_layers=c.num_layers,num_heads=c.num_heads,
                                     text_encoded_dim=c.text_dim)
        # XPos caches a length-centered scale. Reusing a longer sequence's
        # cached prefix changes later short-sequence joint motion/text attention.
        # Use the library's uncached per-call computation so save/resume and
        # validation are independent of previous batch lengths.
        for block in self.denoiser.transformer_blocks:
            block.attn.ROPE.cache_if_possible=c.rope_cache
        # Preserve the release core and its optional branches, but freeze paths
        # that are never supplied by pure-text Event/FullSeq training.
        inactive=('source','hint','style','content','role_embed','time_text_embed')
        self.inactive_parameters=[]
        for name,p in self.denoiser.named_parameters():
            if any(tag in name for tag in inactive):
                p.requires_grad_(False);self.inactive_parameters.append(name)

    def _text(self,conds,mask,force_mask=False):
        valid=mask.to(device=conds.device,dtype=torch.bool)
        if force_mask:valid=torch.zeros_like(valid)
        elif self.training and self.cfg.cond_mask_prob:
            valid=valid & (torch.rand(conds.shape[0],1,device=conds.device)>=self.cfg.cond_mask_prob)
        # The original core takes prefix lengths. Stable compaction translates
        # arbitrary masks without admitting padded features as valid text.
        order=torch.argsort((~valid).long(),dim=1,stable=True)
        packed=conds.gather(1,order[...,None].expand(-1,-1,conds.shape[-1]))
        packed_valid=valid.gather(1,order)
        return torch.where(packed_valid[...,None],packed,torch.zeros_like(packed)),valid.sum(1)

    def forward_step(self,x,t,conds,conds_mask,attention_mask,force_mask=False):
        if x.ndim!=3 or x.shape[-1]!=self.cfg.motion_dim:raise ValueError('Expected whole-body motion [B,T,141]')
        b,tp,_=x.shape
        if t.ndim==2:
            if t.shape!=(b,tp) or not torch.equal(t,t[:,:1].expand_as(t)):
                raise ValueError('MotionLab core requires one shared flow time per sequence; varying block times are unsupported')
            t=t[:,0]
        if t.shape!=(b,):raise ValueError('Expected time [B]')
        valid=attention_mask.to(device=x.device,dtype=torch.bool)
        lengths=valid.sum(1)
        prefix=torch.arange(tp,device=x.device)[None,:]<lengths[:,None]
        if not torch.equal(valid,prefix) or bool((lengths<=0).any()):raise ValueError('Motion validity must be a nonempty prefix')
        text,text_lengths=self._text(conds,conds_mask,force_mask)
        motion=torch.where(valid[:,:,None],x,torch.zeros_like(x))
        pred=self.denoiser(instructions=None,timestep=t*self.cfg.time_scale,hidden_states=motion,
                           target_lengths=lengths.tolist(),target_lengths_z=None,
                           text=[text],text_lengths=text_lengths.tolist())[0]
        return torch.where(valid[:,:,None],pred,torch.zeros_like(x))

    def forward(self,motions,conds,conds_mask,m_lens):
        if motions.ndim!=3 or motions.shape[-1]!=self.cfg.motion_dim:raise ValueError('Expected motion [B,T,141]')
        b,tp,_=motions.shape
        lens=m_lens.to(device=motions.device,dtype=torch.long)
        if lens.shape!=(b,) or bool(((lens<1)|(lens>tp)).any()):raise ValueError('Invalid frame lengths')
        valid=torch.arange(tp,device=motions.device)[None,:]<lens[:,None]
        clean=torch.where(valid[:,:,None],motions,torch.zeros_like(motions))
        noise=torch.randn_like(clean)
        # Keep the native global-time architecture. Match the project's
        # convention: x(t)=t*clean+(1-t)*noise, target velocity=clean-noise.
        t=torch.rand(b,device=clean.device)
        xt=t[:,None,None]*clean+(1-t[:,None,None])*noise
        prediction=self.forward_step(xt,t,conds,conds_mask,valid)
        pm=(prediction-(clean-noise)).square().mean(-1);denom=valid.sum().clamp_min(1)
        zero=torch.zeros((),device=pm.device,dtype=pm.dtype)
        loss=torch.where(valid,pm,zero).sum()/denom
        diag={'whole_body':float(loss.detach())}
        return loss,diag,torch.where(valid,pm,zero)

    @torch.no_grad()
    def generate(self,conds,conds_mask,motion_lens,cond_scale=1.0):
        was_training=self.training;self.eval()
        try:
            lens=torch.as_tensor(motion_lens,device=conds.device,dtype=torch.long)
            if lens.shape!=(conds.shape[0],) or bool((lens<1).any()):raise ValueError('Invalid generation lengths')
            tp=int(lens.max())
            valid=torch.arange(tp,device=conds.device)[None,:]<lens[:,None]
            x=torch.randn(conds.shape[0],tp,self.cfg.motion_dim,device=conds.device)
            steps=self.cfg.sampling_timesteps
            for i in range(steps):
                t=torch.full((x.shape[0],),i/steps,device=x.device)
                v=self.forward_step(x,t,conds,conds_mask,valid)
                if cond_scale!=1:
                    uncond=self.forward_step(x,t,conds,conds_mask,valid,force_mask=True)
                    v=uncond+cond_scale*(v-uncond)
                x=x+v/steps
                x=torch.where(valid[:,:,None],x,torch.zeros_like(x))
            return x
        finally:self.train(was_training)
