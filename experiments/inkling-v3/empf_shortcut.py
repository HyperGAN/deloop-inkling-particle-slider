"""Band-local response binding for the Inkling product's stock ParticleGAN EMPF game."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.metadata import version

import torch
from particlegan import get_recipe
from particle_sliders.audio import ARLastHiddenResponseAdapter, AudioResponseCritic
from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.field_critic import seed_initialization_rng

from deloop_inkling.attention import Slider
from inkling2_sliders.slider import _initialize
from inkling2_sliders.cli import rate_options

BAND = tuple(range(6,18))
WIDTH = 2304
STEPS = 3360
SEED = 17
SCREEN = 112


@dataclass(frozen=True)
class Row:
    index: int
    prompt_ids: tuple
    neutral: torch.Tensor
    target: torch.Tensor


@contextmanager
def count_blocks(model):
    calls = [0]*24
    with ExitStack() as hooks:
        for i, layer in enumerate(model.model.layers):
            def count(module,args,idx=i):
                calls[idx]+=1
            hooks.enter_context(layer.register_forward_pre_hook(count))
        yield calls


def passes(runtime,n):
    runtime.model.model.config.loop_num_passes=n
    runtime.model.config.loop_num_passes=n


def one_band(runtime,entry):
    hidden, blocks, kwargs = entry
    outputs=[]
    for i in BAND:
        layer=runtime.model.model.layers[i]
        current=layer(hidden,blocks,**kwargs[i])
        if layer.is_block_boundary:
            blocks=torch.cat((blocks,hidden.unsqueeze(-2)),dim=-2)
        outputs.append(current[:,-1,:].float())
        # Connect every q/o branch to its own output. Later layers see the actual
        # upstream values; their response gradients stop at the block input.
        hidden,blocks=current.detach(),blocks.detach()
    return torch.stack(outputs,dim=1)


@torch.no_grad()
def prepare(runtime, texts):
    entries, pairs = [],[]
    for text in texts:
        ids=runtime.tokenizer(text,return_tensors="pt").input_ids.to(runtime.device)
        token_ids=tuple(ids[0].tolist())
        responses=[]
        for depth in (1,3):
            passes(runtime,depth)
            states,kw,entry={}, {}, []
            with ExitStack() as hooks, count_blocks(runtime.model) as counts:
                for i in BAND:
                    def capture(layer,args,kwargs,output,idx=i):
                        states[idx]=output[:,-1,:].float()
                        if depth==1:
                            kw[idx]=dict(kwargs)
                            if idx==6:
                                entry.extend(args[:2])
                    hooks.enter_context(runtime.model.model.layers[i].register_forward_hook(capture,with_kwargs=True))
                runtime.model.model(input_ids=ids,use_cache=False)
            if counts!=[depth if i in BAND else 1 for i in range(24)]:
                raise RuntimeError(f"incorrect native target counts: {counts}")
            response=torch.stack([states[i] for i in BAND],dim=1)
            if depth==1:
                entry=(*entry,kw)
                with count_blocks(runtime.model) as counts:
                    local=one_band(runtime,entry)
                if counts!=[int(i in BAND) for i in range(24)] or not torch.equal(local,response):
                    raise RuntimeError("cached band differs from full native single pass")
                entries.append(entry)
            responses.append(response)
        pairs.append((token_ids,*responses))
    # Normalize the 12 response coordinates using only training prompt pairs.
    # Shared game, critic penalty, optimizer, prior and EMPF objective stay stock.
    rms=torch.cat([((target-neutral)**2).mean(-1) for _,neutral,target in pairs]).mean(0).sqrt().view(1,12,1)
    if not torch.isfinite(rms).all() or rms.min()<=0:
        raise ValueError("invalid native loop response scale")
    rows=[Row(i,ids,(n/rms).flatten(1).contiguous(),(t/rms).flatten(1).contiguous())
          for i,(ids,n,t) in enumerate(pairs)]
    # Condition on the frozen first band's input, the two native depths and
    # the prompt length, shared by the real and generated samples.
    conditions=torch.cat([torch.cat((entry[0][:,-1,:].float(),
                                      rms.new_tensor([[1.,3.,float(len(row.prompt_ids)),1.]])),dim=1)
                          for entry,row in zip(entries,rows,strict=True)])
    passes(runtime,1)
    return entries,rows,rms,conditions


class ShortcutResponse(ARLastHiddenResponseAdapter):
    family="inkling-deloop-band-empf"

    def __init__(self,runtime,entries,rms):
        self.runtime=runtime
        self.entries=entries
        self.rms=rms
        self.initialization=None
        slider=Slider(runtime.model.model,BAND)
        try:
            super().__init__(runtime.model.model,slider,model_identity=runtime.identity,
                             penalty_input_domain="continuous")
        except BaseException:
            slider.close()
            raise

    def generated(self,row):
        with self.network.scaled(1.):
            return (one_band(self.runtime,self.entries[row.index])/self.rms).flatten(1)

    def metadata(self):
        return dict(family=self.family,model_identity=self.runtime.identity,targets=self.slider.names,
                    response_width=WIDTH*len(BAND),response_coordinates="last-token layer exits 6..17 / train delta RMS",
                    teacher="native T3 last firing at each band layer",student="native T1 detached inter-layer credit",
                    normalization=self.rms.flatten().tolist(),initialization=self.initialization,
                    response_domain="continuous_vector",trained_scales=[1.])


def build_game(runtime,data,arm):
    if version("particlegan")!="0.12.0" or version("particle-sliders-core")!="0.15.3":
        raise RuntimeError("requires Inkling product ParticleGAN 0.12.0 and Core 0.15.3")
    entries,rows,rms,conditions=data
    recipe=get_recipe("empf",batch_size=2,total_steps=STEPS)
    rates={name:options for name,_,options in rate_options(recipe)}
    seed_initialization_rng(SEED,[runtime.device.index])
    native=ShortcutResponse(runtime,entries,rms)
    try:
        critic=AudioResponseCritic(WIDTH*len(BAND),conditions.shape[1]).to(runtime.device)
        native.initialization=_initialize(native,critic,SEED,"inkling-v3-deloop-band-empf-common-start")
        game=ConditionalParticleGAN(native,rows,critic,conditions=conditions,particles=native.particles,
                      preset="empf",optimizer_dense_profile="recipe",response_domain="continuous_vector",
                      penalty_input_domain="continuous",total_steps=STEPS,seed=SEED,batch_size=2,
                      recipe_overrides=rates[arm])
        if game.recipe.effective_critic_formulation!="empf" or game.recipe.ema_decay!=0. or game.prior.z is not native.particles:
            raise RuntimeError("unexpected game formulation, EMA or prior ownership")
        return native,game
    except BaseException:
        native.slider.close()
        raise
