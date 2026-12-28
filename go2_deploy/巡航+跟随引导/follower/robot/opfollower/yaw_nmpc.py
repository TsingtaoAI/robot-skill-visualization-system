"""Native yaw-only IBVS-NMPC, no network or actuator output.

The caller must supply camera-model parameters and the last applied yaw rate.
This uses the OP-Follower yaw model/cost with a 2 s, 20 Hz horizon. Forward
depth control, KF prediction and APF avoidance are not part of this reduction.
"""
import ctypes as c
import json
import math
from pathlib import Path
import time


class NativeYawNmpc:
    def __init__(self,root,fx,cx,width=640,yaw_limit_rps=None):
        if not all(math.isfinite(v) for v in (fx,cx,width)) or fx<=0 or not 0<cx<width:
            raise ValueError('Explicit finite camera parameters required')
        self.fx,self.cx,self.width=fx,cx,width
        root=Path(root)
        self.spec=json.loads((root/'native/yaw_solver.json').read_text())
        if yaw_limit_rps is not None:
            if not math.isfinite(yaw_limit_rps) or not 0<yaw_limit_rps<=self.spec['yaw_limit_rps']:
                raise ValueError('Yaw limit must stay within the compiled envelope')
            self.spec['yaw_limit_rps']=yaw_limit_rps
        self.dependencies=[c.CDLL(str(root/'vendor/acados/lib'/name),mode=c.RTLD_GLOBAL)
                           for name in ('libblasfeo.so','libhpipm.so')]
        self.api=c.CDLL(str(root/'vendor/acados/lib/libacados.so'),mode=c.RTLD_GLOBAL)
        self.lib=c.CDLL(str(root/'native/libopf_yaw.so'))
        prefix=self.spec['symbol_prefix']+'_acados_'
        def bind(name,args,restype=c.c_int):
            fn=getattr(self.lib,prefix+name);fn.argtypes=args;fn.restype=restype;return fn
        ptr=c.c_void_p;dbl=c.POINTER(c.c_double)
        self._free=bind('free',[ptr]);self._free_capsule=bind('free_capsule',[ptr])
        self._reset=bind('reset',[ptr,c.c_int,c.c_int,c.c_int,c.c_int])
        self._solve=bind('solve',[ptr])
        self.capsule=bind('create_capsule',[],ptr)()
        self.created=False
        if not self.capsule:raise RuntimeError('Cannot allocate yaw solver')
        try:
            if bind('create',[ptr])(self.capsule):raise RuntimeError('Cannot create yaw solver')
            self.created=True
            for key in ('config','dims','in','out'):
                setattr(self,key,bind('get_nlp_'+key,[ptr],ptr)(self.capsule))
            self._set=self.api.ocp_nlp_out_set
            self._set.argtypes=[ptr,ptr,ptr,ptr,c.c_int,c.c_char_p,ptr];self._set.restype=None
            self._get=self.api.ocp_nlp_out_get
            self._get.argtypes=[ptr,ptr,ptr,c.c_int,c.c_char_p,ptr];self._get.restype=None
            self._bound=self.api.ocp_nlp_constraints_model_set
            self._bound.argtypes=[ptr,ptr,ptr,ptr,c.c_int,c.c_char_p,ptr];self._bound.restype=c.c_int
            params=(c.c_double*2)(fx,cx)
            update=bind('update_params',[ptr,c.c_int,dbl,c.c_int])
            for stage in range(self.spec['horizon_steps']+1):
                if update(self.capsule,stage,params,2):raise RuntimeError('Camera parameter update failed')
            for stage in range(self.spec['horizon_steps']):
                for field,value in ((b'lbu',-self.spec['yaw_limit_rps']),(b'ubu',self.spec['yaw_limit_rps'])):
                    bound=(c.c_double*1)(value)
                    self._bound(self.config,self.dims,self.__dict__['in'],self.out,stage,field,bound)
            self.reset()
        except BaseException:
            self.close();raise

    def reset(self):
        self._reset(self.capsule,1,0,0,0)
        self.initialized=False

    def solve(self,pixel,previous_yaw=0.):
        if (not math.isfinite(pixel) or not 0<=pixel<=self.width or
                not math.isfinite(previous_yaw) or abs(previous_yaw)>self.spec['yaw_limit_rps']+1e-6):
            raise ValueError('Invalid yaw observation or applied command')
        x=(c.c_double*2)(pixel,previous_yaw)
        if not self.initialized:
            zero=(c.c_double*1)(0.)
            for stage in range(self.spec['horizon_steps']+1):
                self._set(self.config,self.dims,self.out,self.__dict__['in'],stage,b'x',x)
                if stage<self.spec['horizon_steps']:
                    self._set(self.config,self.dims,self.out,self.__dict__['in'],stage,b'u',zero)
            self.initialized=True
        for field in (b'lbx',b'ubx'):
            self._bound(self.config,self.dims,self.__dict__['in'],self.out,0,field,x)
        began=time.perf_counter();status=self._solve(self.capsule)
        output=(c.c_double*1)()
        self._get(self.config,self.dims,self.out,0,b'u',output)
        elapsed=(time.perf_counter()-began)*1000
        yaw=output[0];limit=self.spec['yaw_limit_rps']
        ok=status==0 and math.isfinite(yaw) and abs(yaw)<=limit+1e-5
        if not ok:self.reset()
        return dict(ok=ok,status=status,yaw_rps=max(-limit,min(limit,yaw)) if ok else 0.,solve_ms=elapsed)

    def close(self):
        if self.capsule:
            if self.created:self._free(self.capsule)
            self._free_capsule(self.capsule);self.capsule=None
