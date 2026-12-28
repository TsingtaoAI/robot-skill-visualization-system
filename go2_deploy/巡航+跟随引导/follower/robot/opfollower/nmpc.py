"""ACADOS implementation of the paper's horizon/cost, with explicit body signs.

The augmented last-command state implements the Q_delta_u term without a
noncausal reference. This module does not publish or transmit any command.
"""
import os
from pathlib import Path
import time
import numpy as np
from .geometry import follow_state_bounds


class AcadosFollower:
    def __init__(self,camera,build_dir='build/acados',horizon=100,dt=.02,
                 velocity_max=.8,yaw_max=.8,pixel_reference=None):
        import casadi as ca
        from acados_template import AcadosModel,AcadosOcp,AcadosOcpSolver
        self.camera=camera;self.horizon=horizon;self.dt=dt
        self.pixel_reference = camera.cx if pixel_reference is None else pixel_reference
        self.previous=np.zeros(2)
        self.velocity_max=velocity_max;self.yaw_max=yaw_max
        root=Path(build_dir).resolve();root.mkdir(parents=True,exist_ok=True)
        x=ca.SX.sym('x',4);u=ca.SX.sym('u',2)
        z,pixel,vprev,wprev=ca.vertsplit(x);v,w=ca.vertsplit(u)
        offset=pixel-camera.cx
        model=AcadosModel();model.name='opf_body_ibvs'
        model.x=x;model.u=u
        model.disc_dyn_expr=ca.vertcat(z-dt*v,
            pixel+dt*(offset/z*v+(camera.fx+offset**2/camera.fx)*w),v,w)
        residual=ca.vertcat(z,pixel,v,w,v-vprev,w-wprev)
        model.cost_y_expr=residual;model.cost_y_expr_e=ca.vertcat(z,pixel)
        ocp=AcadosOcp();ocp.model=model
        ocp.code_export_directory=str(root/'code')
        ocp.solver_options.N_horizon=horizon;ocp.solver_options.tf=horizon*dt
        ocp.cost.cost_type='NONLINEAR_LS';ocp.cost.cost_type_e='NONLINEAR_LS'
        ocp.cost.W=2*np.diag([.7,.0001,.5,10.,.2,2.])
        ocp.cost.W_e=2*np.diag([.7,.0001])
        ocp.cost.yref=np.array([2.,self.pixel_reference,0.,0.,0.,0.])
        ocp.cost.yref_e=np.array([2.,self.pixel_reference])
        ocp.constraints.idxbu=np.array([0,1]);ocp.constraints.lbu=np.array([0.,-yaw_max])
        ocp.constraints.ubu=np.array([velocity_max,yaw_max])
        ocp.constraints.idxbx=np.array([0,1])
        lower, upper = follow_state_bounds(camera.width)
        ocp.constraints.lbx = np.array(lower)
        ocp.constraints.ubx = np.array(upper)
        ocp.constraints.idxbx_e=np.array([0,1]);ocp.constraints.lbx_e=ocp.constraints.lbx.copy();ocp.constraints.ubx_e=ocp.constraints.ubx.copy()
        ocp.constraints.x0=np.array([2.,self.pixel_reference,0.,0.])
        ocp.solver_options.integrator_type='DISCRETE'
        ocp.solver_options.qp_solver='PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N=10
        ocp.solver_options.hessian_approx='GAUSS_NEWTON'
        ocp.solver_options.nlp_solver_type='SQP_RTI'
        ocp.solver_options.print_level=0
        self.solver=AcadosOcpSolver(ocp,json_file='ocp.json')
        for k in range(horizon+1):self.solver.set(k,'x',ocp.constraints.x0)
        for k in range(horizon):self.solver.set(k,'u',np.zeros(2))

    def solve(self,state):
        state=np.asarray(state,dtype=float)
        if state.shape!=(2,) or not np.all(np.isfinite(state)) or state[0]<=0:
            raise ValueError('A valid metric depth and pixel are required')
        x0=np.r_[state,self.previous]
        self.solver.set(0,'lbx',x0);self.solver.set(0,'ubx',x0)
        began=time.perf_counter();status=self.solver.solve();elapsed=time.perf_counter()-began
        control=np.asarray(self.solver.get(0,'u'),dtype=float)
        if status!=0 or not np.all(np.isfinite(control)):
            self.previous=np.zeros(2)
            return dict(ok=False,status=int(status),command=np.zeros(3),solve_ms=elapsed*1000)
        control=np.clip(control,[0.,-self.yaw_max],[self.velocity_max,self.yaw_max])
        self.previous=control.copy()
        return dict(ok=True,status=0,command=np.array([control[0],0.,control[1]]),solve_ms=elapsed*1000)

    def reset(self):
        self.previous=np.zeros(2)
        self.solver.reset()
        for k in range(self.horizon+1):
            self.solver.set(k,'x',np.array([2.,self.pixel_reference,0.,0.]))
        for k in range(self.horizon):self.solver.set(k,'u',np.zeros(2))
