"""Native two-input solver for short, supervised translation commissioning."""
import ctypes as c
import json
import math
from pathlib import Path
import time
from .geometry import follow_state_bounds


class NativeFollowNmpc:
    def __init__(self,root,fx,cx,width=640,continuous=False,paper=False):
        if not all(math.isfinite(v) for v in (fx,cx,width)) or fx<=0 or not 0<cx<width:
            raise ValueError('Explicit finite camera parameters required')
        self.fx,self.cx,self.width=fx,cx,width;root=Path(root)
        variant = 'paper' if paper else 'continuous' if continuous else 'follow'
        self.spec=json.loads((root/'native'/f'{variant}_solver.json').read_text())
        if paper and any(abs(a-b) > 1e-5 for a,b in zip((fx,cx,width),self.spec['camera'])):
            raise ValueError('D435i intrinsics differ from the generated paper solver')
        self.dependencies=[c.CDLL(str(root/'vendor/acados/lib'/name),mode=c.RTLD_GLOBAL)
                           for name in ('libblasfeo.so','libhpipm.so')]
        self.api=c.CDLL(str(root/'vendor/acados/lib/libacados.so'),mode=c.RTLD_GLOBAL)
        self.lib=c.CDLL(str(root/'native'/f'libopf_{variant}.so'));prefix=self.spec['symbol_prefix']+'_acados_'
        ptr=c.c_void_p;dbl=c.POINTER(c.c_double)
        def bind(name,args,restype=c.c_int):
            fn=getattr(self.lib,prefix+name);fn.argtypes=args;fn.restype=restype;return fn
        self._free=bind('free',[ptr]);self._free_capsule=bind('free_capsule',[ptr])
        self._reset=bind('reset',[ptr,c.c_int,c.c_int,c.c_int,c.c_int]);self._solve=bind('solve',[ptr])
        self.capsule=bind('create_capsule',[],ptr)();self.created=False
        if not self.capsule:raise RuntimeError('Cannot allocate follow solver')
        try:
            if bind('create',[ptr])(self.capsule):raise RuntimeError('Cannot create follow solver')
            self.created=True
            for key in ('config','dims','in','out'):
                setattr(self,key,bind('get_nlp_'+key,[ptr],ptr)(self.capsule))
            self._set=self.api.ocp_nlp_out_set
            self._set.argtypes=[ptr,ptr,ptr,ptr,c.c_int,c.c_char_p,ptr];self._set.restype=None
            self._get=self.api.ocp_nlp_out_get
            self._get.argtypes=[ptr,ptr,ptr,c.c_int,c.c_char_p,ptr];self._get.restype=None
            self._bound=self.api.ocp_nlp_constraints_model_set
            self._bound.argtypes=[ptr,ptr,ptr,ptr,c.c_int,c.c_char_p,ptr];self._bound.restype=c.c_int
            if paper:
                # The installed solver was generated with a 3 m ceiling and
                # cropped image. A farther target cannot re-enter in one 20 ms step.
                lower, upper = follow_state_bounds(width)
                bounds = [(b'lbx', (c.c_double*2)(*lower)), (b'ubx', (c.c_double*2)(*upper))]
                for stage in range(1, self.spec['horizon_steps'] + 1):
                    for field, values in bounds:
                        if self._bound(self.config, self.dims, self.__dict__['in'], self.out,
                                       stage, field, values):
                            raise RuntimeError('Cannot set follow horizon bounds')
            else:
                update=bind('update_params',[ptr,c.c_int,dbl,c.c_int])
                params=(c.c_double*3)(fx,cx,self.spec['goal_distance_m'])
                for stage in range(self.spec['horizon_steps']+1):
                    if update(self.capsule,stage,params,3):raise RuntimeError('Camera parameter update failed')
            self.reset()
        except BaseException:self.close();raise

    def reset(self):
        self._reset(self.capsule,1,0,0,0);self.initialized=False

    def solve(self,distance,pixel,previous=(0.,0.),velocity_limit=.15):
        values=(distance,pixel,velocity_limit,*previous)
        yaw_limit=self.spec['yaw_limit_rps']
        if (len(previous)!=2 or not all(math.isfinite(v) for v in values)
                or not .3<distance<6. or not 0<=pixel<=self.width
                or not 0<=previous[0]<=self.spec['velocity_limit_mps']+.000001 or abs(previous[1])>yaw_limit+.000001
                or not 0<=velocity_limit<=self.spec['velocity_limit_mps']):
            raise ValueError('Invalid forward trial observation or applied command')
        x=(c.c_double*4)(distance,pixel,*previous)
        if not self.initialized:
            zero=(c.c_double*2)(0.,0.)
            for stage in range(self.spec['horizon_steps']+1):
                self._set(self.config,self.dims,self.out,self.__dict__['in'],stage,b'x',x)
                if stage<self.spec['horizon_steps']:
                    self._set(self.config,self.dims,self.out,self.__dict__['in'],stage,b'u',zero)
            self.initialized=True
        upper=(c.c_double*2)(velocity_limit,self.spec['yaw_limit_rps'])
        for stage in range(self.spec['horizon_steps']):
            self._bound(self.config,self.dims,self.__dict__['in'],self.out,stage,b'ubu',upper)
        for field in (b'lbx',b'ubx'):
            self._bound(self.config,self.dims,self.__dict__['in'],self.out,0,field,x)
        began=time.perf_counter();status=self._solve(self.capsule)
        output=(c.c_double*2)();self._get(self.config,self.dims,self.out,0,b'u',output)
        v,w=output;elapsed=(time.perf_counter()-began)*1000
        ok=status==0 and all(math.isfinite(a) for a in (v,w)) and -.00001<=v<=velocity_limit+.00001 and abs(w)<=yaw_limit+.00001
        if not ok:self.reset()
        return dict(ok=ok,status=status,velocity_mps=max(0.,min(velocity_limit,v)) if ok else 0.,
                    yaw_rps=max(-yaw_limit,min(yaw_limit,w)) if ok else 0.,solve_ms=elapsed)

    def close(self):
        if self.capsule:
            if self.created:self._free(self.capsule)
            self._free_capsule(self.capsule);self.capsule=None
