"""Inverse kinematics solvers.

:class:`RT_IK` solves each frame on its own (``ik_type = "sbs"``), as a damped
quadratic program. :class:`RT_SWIKA_FATROP` and :class:`RT_SWIKA_ACADOS` solve
the moving-horizon problem over the last ``N`` frames (``ik_type = "mhe"``),
with fatrop or acados. :class:`~rtcosmik.pipeline.solver.HumanSolver` chooses
and drives them from the settings; use it rather than these classes directly.
"""
import pinocchio as pin
import casadi
import pinocchio.casadi as cpin
import quadprog
from typing import Dict, List
import numpy as np
import os
import subprocess

from rtcosmik.ik import ocp_model

# acados is an optional backend: keep ik.py importable (e.g. for the fatrop path)
# even when acados_template is not installed. A clear error is raised only if the
# acados backend is actually selected (see RT_SWIKA_ACADOS).
try:
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
except ImportError:
    AcadosModel = AcadosOcp = AcadosOcpSolver = None

def quadprog_solve_qp(P: np.ndarray, q: np.ndarray, G: np.ndarray=None, h: np.ndarray=None, A: np.ndarray=None, b: np.ndarray=None):
    """_Set up the qp solver using quadprog API_

    Args:
        P (np.ndarray): _Hessian matrix of the qp_
        q (np.ndarray): _Gradient vector of the qp_
        G (np.ndarray, optional): _Inequality constraints matrix_. Defaults to None.
        h (np.ndarray, optional): _Vector for inequality constraints_. Defaults to None.
        A (np.ndarray, optional): _Equality constraints matrix_. Defaults to None.
        b (np.ndarray, optional): _Vector for equality constraints_. Defaults to None.

    Returns:
        _launch solve_qp of quadprog solver_
    """
    qp_G = .5 * (P + P.T) + np.eye(P.shape[0])*(1e-8)   # make sure P is symmetric, pos,def
    qp_a = -q
    if A is not None:
        qp_C = -np.vstack([A, G]).T
        qp_b = -np.hstack([b, h])
        meq = A.shape[0]
    else:  # no equality constraint
        qp_C = -G.T
        qp_b = -h
        meq = 0
    return quadprog.solve_qp(qp_G, qp_a, qp_C, qp_b, meq)[0] 

class RT_IK:
    """_Class to manage multi body IK problem using qp solver quadprog_
    """
    def __init__(self,model: pin.Model, dict_m: Dict, q0: np.ndarray, keys_to_track_list: List, dt: float, omega: Dict, dict_dof_to_keypoints=None, with_freeflyer=True) -> None:
        """_Init of the class _

        Args:
            model (pin.Model): _Pinocchio biomechanical model_
            dict_m (Dict): _a dictionnary containing the measures of the landmarks_
            q0 (np.ndarray): _initial configuration_
            keys_to_track_list (List): _name of the points to track from the dictionnary_
            dt (float): _Sampling rate of the data_
            dict_dof_to_keypoints (Dict): _a dictionnary linking frame of pinocchio model to measurements. Default to None if the pinocchio model has the same frame naming than the measurements_
            with_freeflyer (boolean): _tells if the pinocchio model has a ff or not. Default to True.
        """
        self._model = model
        self._nq = self._model.nq
        self._nv = self._model.nv
        self._data = self._model.createData()
        self._dict_m = dict_m
        self._q0 = q0
        self._dt = dt # TO SET UP : FRAMERATE OF THE DATA
        self._with_freeflyer = with_freeflyer
        self._keys_to_track_list = keys_to_track_list
        # Ensure dict_dof_to_keypoints is either a valid dictionary or None
        self._dict_dof_to_keypoints = dict_dof_to_keypoints if dict_dof_to_keypoints is not None else None
        # Reverse keys and values
        self._dict_keypoints_to_dof = {value: key for key, value in dict_dof_to_keypoints.items()} if dict_dof_to_keypoints is not None else None

        # Casadi framework 
        self._cmodel = cpin.Model(self._model)
        self._cdata = self._cmodel.createData()

        cq = casadi.SX.sym("q",self._nq,1)
        cdq = casadi.SX.sym("dq",self._nv,1)

        cpin.framesForwardKinematics(self._cmodel, self._cdata, cq)
        self._integrate = casadi.Function('integrate',[ cq,cdq ],[cpin.integrate(self._cmodel,cq,cdq) ])

        self._new_key_list = []
        cfunction_list = []

        if self._dict_dof_to_keypoints:
            for key in self._keys_to_track_list:
                index_mk = self._cmodel.getFrameId(key)
                if index_mk >= len(self._model.frames.tolist()): # Check that the frame is in the model
                    new_index_mk = self._cmodel.getFrameId(self._dict_keypoints_to_dof[key])
                    new_key = self._dict_keypoints_to_dof[key].replace('.','')
                    self._new_key_list.append(new_key)
                    function_mk = casadi.Function(f'f_{new_key}',[cq],[self._cdata.oMf[new_index_mk].translation])
                    cfunction_list.append(function_mk)
                elif index_mk < len(self._model.frames.tolist()): # Check that the frame is in the model
                    new_key = key.replace('.','')
                    self._new_key_list.append(key)
                    function_mk = casadi.Function(f'f_{new_key}',[cq],[self._cdata.oMf[index_mk].translation])
                    cfunction_list.append(function_mk)
        else:
            for key in self._keys_to_track_list:
                index_mk = self._cmodel.getFrameId(key)
                if index_mk < len(self._model.frames.tolist()): # Check that the frame is in the model
                    new_key = key.replace('.','')
                    self._new_key_list.append(key)
                    function_mk = casadi.Function(f'f_{new_key}',[cq],[self._cdata.oMf[index_mk].translation])
                    cfunction_list.append(function_mk)

        self._cfunction_dict=dict(zip(self._new_key_list,cfunction_list))

        # Create a list of keys excluding the specified key
        self._keys_list = [key for key in self._dict_m.keys() if key !='Time']

        pin.forwardKinematics(self._model, self._data, self._q0)
        pin.updateFramePlacements(self._model, self._data)

        markers_est_pos = []
        if self._dict_dof_to_keypoints:
            # If a mapping dictionary is provided, use it
            for key in self._keys_to_track_list:
                frame_id = self._dict_dof_to_keypoints.get(key)
                if frame_id:
                    markers_est_pos.append(self._data.oMf[self._model.getFrameId(frame_id)].translation.reshape((3, 1)))
        else:
            # Direct linking with Pinocchio model frames
            for key in self._keys_to_track_list:
                markers_est_pos.append(self._data.oMf[self._model.getFrameId(key)].translation.reshape((3, 1)))

        self._dict_m_est = dict(zip(self._keys_to_track_list, markers_est_pos))

        # Quadprog and qp settings
        self._K_ii=0.5
        self._K_lim=0.75
        self._damping=1e-3
        self._max_iter = 3
        self._threshold = 0.01

        # Line search tuning 
        self._alpha = 1.0 # Full step each line search starts from 
        self._c = 0.5 # Backtracking line search factor 
        self._beta = 0.8 # Reduction factor 

        # #TODO: Change the mapping and adapt it to the model
        # self._mapping_joint_angle = dict(zip(['FF_TX','FF_TY','FF_TZ','FF_Rquat0','FF_Rquat1','FF_Rquat2','FF_Rquat3','L5S1_FE','L5S1_RIE','RShoulder_FE','RShoulder_AA','RShoulder_RIE','RElbow_FE','RElbow_PS','RHip_FE','RHip_AA','RHip_RIE','RKnee_FE','RAnkle_FE'],np.arange(0,self._nq,1)))
        self.omega = omega

    def calculate_RMSE_dicts(self, meas:Dict, est:Dict)->float:
        """_Calculate the RMSE between a dictionnary of markers measurements and markers estimations_

        Args:
            meas (Dict): _Measured markers_
            est (Dict): _Estimated markers_

        Returns:
            float: _RMSE value for all the markers_
        """

        # Initialize lists to store all the marker positions
        all_est_pos = []
        all_meas_pos = []

        # Concatenate all marker positions and measurements
        for key in self._keys_to_track_list:
            all_est_pos.append(est[key])
            all_meas_pos.append(meas[key])

        # Convert lists to numpy arrays
        all_est_pos = np.concatenate(all_est_pos)
        all_meas_pos = np.concatenate(all_meas_pos)

        # Calculate the global RMSE
        rmse = np.sqrt(np.mean((all_meas_pos - all_est_pos) ** 2))

        return rmse
    
    def update_marker_estimates(self, q0):
        """Update the estimated marker positions."""
        pin.forwardKinematics(self._model, self._data, q0)
        pin.updateFramePlacements(self._model, self._data)  

        for key in self._keys_to_track_list:
            if self._dict_keypoints_to_dof is not None:
                frame_id = self._model.getFrameId(self._dict_keypoints_to_dof[key])
            else:
                frame_id = self._model.getFrameId(key)
            self._dict_m_est[key] = self._data.oMf[frame_id].translation.reshape((3, 1))


    def solve_ik_sample_quadprog(self)->np.ndarray:
        """_Solve the ik optimisation problem : q* = argmin(||P_m - P_e||^2 + lambda|q_init - q|) st to q_min <= q <= q_max for a given sample _
        """

        q0=pin.normalize(self._model,self._q0)
        
        if self._with_freeflyer:
            G= np.concatenate((np.zeros((2*(self._nv-6),6)),np.concatenate((np.eye(self._nv-6),-np.eye(self._nv-6)),axis=0)),axis=1)

            Delta_q_max = (-q0[7:]+ self._model.upperPositionLimit[7:])
            Delta_q_min = (-q0[7:]+ self._model.lowerPositionLimit[7:])

        else:
            G=np.concatenate((np.eye(self._nv),-np.eye(self._nv)),axis=0) # Inequality matrix size number of inequalities (=nv) \times nv

            Delta_q_max = pin.difference(
                self._model, q0, self._model.upperPositionLimit
            )
            Delta_q_min = pin.difference(
                self._model, q0, self._model.lowerPositionLimit
            )

        p_max = self._K_lim * Delta_q_max
        p_min = self._K_lim * Delta_q_min
        h = np.hstack([p_max, -p_min])
        
        # Reset estimated markers dict 
        self.update_marker_estimates(q0)
        
        nb_iter = 0

        rmse = self.calculate_RMSE_dicts(self._dict_m,self._dict_m_est)

        while rmse > self._threshold and nb_iter<self._max_iter:
            # Set QP matrices 
            P=np.zeros((self._nv,self._nv)) # Hessian matrix size nv \times nv
            q=np.zeros((self._nv,)) # Gradient vector size nv

            pin.forwardKinematics(self._model, self._data, q0)
            pin.updateFramePlacements(self._model,self._data)

            for marker_name in self._keys_to_track_list:

                v_ii=(self._dict_m[marker_name].reshape((3,))-self._dict_m_est[marker_name].reshape((3,)))/self._dt

                mu_ii=self._damping*np.dot(v_ii.T,v_ii)

                if self._dict_keypoints_to_dof is not None :
                    J_ii=pin.computeFrameJacobian(self._model,self._data,q0,self._model.getFrameId(self._dict_keypoints_to_dof[marker_name]),pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
                else :
                    J_ii=pin.computeFrameJacobian(self._model,self._data,q0,self._model.getFrameId(marker_name),pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
                
                J_ii_reduced=J_ii[:3,:]

                P_ii=np.matmul(J_ii_reduced.T,J_ii_reduced)+mu_ii*np.eye(self._nv)
                P+=P_ii

                q_ii=np.matmul(-self._K_ii*v_ii.T,J_ii_reduced)
                q+=q_ii.flatten()

            # print('Solving ...')
            dq=quadprog_solve_qp(P,q,G,h)

            # Line search, restarted from the full step at every iteration: shrinking
            # self._alpha in place carried the reduction over to every later
            # iteration and frame, so the step size could only decay over a trial.
            initial_rmse = rmse  # Store current RMSE
            alpha = self._alpha
            while alpha > 1e-5:  # Prevent alpha from becoming too small
                q_test = pin.integrate(self._model, q0, dq * alpha * self._dt)

                self.update_marker_estimates(q_test)
                new_rmse = self.calculate_RMSE_dicts(self._dict_m, self._dict_m_est)

                if new_rmse < initial_rmse - self._c * alpha * np.dot(q.T, dq):  # Sufficient decrease condition
                    break  # Sufficient improvement found

                alpha *= self._beta  # Reduce the step size

            q0 = pin.integrate(self._model, q0, dq * alpha * self._dt)

            # Reset estimated markers dict 
            self.update_marker_estimates(q0)
            rmse = self.calculate_RMSE_dicts(self._dict_m,self._dict_m_est)
            nb_iter+=1

        return q0
    
    def solve_ik_sample_casadi(self)->np.ndarray:
        """Solve the same problem as :meth:`solve_ik_sample_quadprog` with CasADi and IPOPT.

        Returns:
            np.ndarray: the configuration ``q`` for this frame.
        """
        # Casadi optimization class
        opti = casadi.Opti()

        # Variables MX type
        DQ = opti.variable(self._nv)
        Q = self._integrate(self._q0,DQ)

        cost = 0

        if self._dict_dof_to_keypoints:
            for key in self._cfunction_dict.keys():
                cost+=self.omega[key]*casadi.sumsqr(self._dict_m[self._dict_dof_to_keypoints[key]]-self._cfunction_dict[key](Q))

        else:
            for key in self._cfunction_dict.keys():
                cost+=self.omega[key]*casadi.sumsqr(self._dict_m[key]-self._cfunction_dict[key](Q))

        # Set the constraint for the joint limits
        if self._with_freeflyer:
            for i in range(7,self._nq):
                opti.subject_to(opti.bounded(self._model.lowerPositionLimit[i],Q[i],self._model.upperPositionLimit[i]))
                opti.subject_to(casadi.sumsqr(Q[3:7])==1)
        else : 
            for i in range(self._nq):
                opti.subject_to(opti.bounded(self._model.lowerPositionLimit[i],Q[i],self._model.upperPositionLimit[i]))
        
        opti.minimize(cost)

        # Set Ipopt options to suppress output
        opts = {
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 50,
            "ipopt.linear_solver": "mumps",
            "print_time":0,
            "expand": True,

            # Tolerance options
            "ipopt.tol": 1e-1,  # Overall tolerance for the optimization problem
            "ipopt.constr_viol_tol": 1e-6,  # Constraint violation tolerance
            "ipopt.compl_inf_tol": 1e-6,  # Complementarity tolerance
            "ipopt.dual_inf_tol": 1e-6,  # Dual infeasibility tolerance
            "ipopt.acceptable_tol": 1e-3,  # Less strict tolerance for acceptable solutions
            "ipopt.acceptable_constr_viol_tol": 1e-5  # Acceptable constraint violation tolerance
        }

        opti.solver("ipopt", opts)
        try:
            sol = opti.solve()
            q = sol.value(Q)
        except:
            q= opti.debug.value(Q)
        
        return q

def _marker_weights(ocp_markers, tracked):
    """1 for each of the OCP's markers that is tracked, 0 for the others."""
    unknown = [m for m in tracked if m not in ocp_markers]
    if unknown:
        raise ValueError(f"cannot track {', '.join(unknown)}: the OCP is built for "
                         f"{list(ocp_markers)}")
    if not tracked:
        raise ValueError("no marker to track: the OCP would fit nothing")
    tracked = set(tracked)
    return np.array([1.0 if m in tracked else 0.0 for m in ocp_markers])


class RT_SWIKA_FATROP:
    """Moving-horizon inverse kinematics solved by fatrop, the reference backend.

    Fits the model to the landmarks of the last ``N`` frames at once; the
    problem is spelled out in :class:`RT_SWIKA_ACADOS`, which solves the same
    one. The subject's geometry is a parameter of the problem, so one
    generated solver serves every person.

    Args:
        pin_model: the human model, with its landmark frames registered.
        keys_to_track: names of the landmarks the OCP is built for, all fitted
            until :meth:`set_tracked_markers` weights some out.
        N: number of frames in the window.
        dict_dof_to_keypoints: mapping from model frame names to landmark names,
            when they differ; None when the frames carry the landmark names.
        with_freeflyer: whether the model has a free-flyer root joint.
        code: ``"c"`` loads the compiled solver ``run_ocp_codegen.py``
            generated; ``"python"`` evaluates the CasADi function directly.
        max_iter: maximum number of fatrop iterations, baked into the solver.
        export_dir: where the generated solver lives, ``ocp/fatrop/...`` by default.
        solver_options: fatrop options overriding ``DEFAULT_SOLVER_OPTIONS``.
    """
    #: fatrop settings baked into the generated function. Overridable so
    #: speed/accuracy profiles can be generated and compared.
    DEFAULT_SOLVER_OPTIONS = {"print_level": 0, "mu_init": 1e-1, "tol": 1e-4}

    #: Inputs of the generated function, in the order solve() passes them.
    INPUT_NAMES = ['Xin', 'Uin', 'marker_meas', 'X0', 'cost_weights', 'dt', 'geom',
                   'lower', 'upper', 'marker_weights']

    def __init__(self, pin_model: pin.Model, keys_to_track: List, N: int,
                 dict_dof_to_keypoints: Dict=None, with_freeflyer=True,
                 code: str = 'python', max_iter: int = None, export_dir: str = None,
                 solver_options: Dict = None):
        # Initialize the Pinocchio model
        self._pin_model = pin_model
        self._nq = self._pin_model.nq
        self._nv = self._pin_model.nv
        self._nx = self._nq + self._nv
        self._nu = self._nv
        self._with_freeflyer = with_freeflyer
        self._max_iter = max_iter  # folded into _solver_options below, so it is fingerprinted

        self._N = N

        self._keys_to_track = keys_to_track
        # A weight per marker, an input too, so a subset needs no regeneration.
        self._marker_weights = np.ones(len(keys_to_track))

        # Ensure dict_dof_to_keypoints is either a valid dictionary or None
        self._dict_dof_to_keypoints = dict_dof_to_keypoints if dict_dof_to_keypoints is not None else None

        self._code = code
        self._compiled = None
        self._solver_options = dict(self.DEFAULT_SOLVER_OPTIONS)
        if solver_options:
            self._solver_options.update(solver_options)
        # Baked into the generated code, so it belongs in the fingerprint.
        if max_iter is not None:
            self._solver_options["nlp_solver_max_iter"] = max_iter
        # max_iter is baked into the generated function, so it must live in the
        # fingerprinted option set. Kept out of it, a change to the iteration
        # budget silently reused an artefact built for a different one.
        if max_iter is not None:
            self._solver_options["max_iter"] = max_iter
        self._export_dir = export_dir or ocp_model.backend_dir("fatrop", horizon=N)

        # Subject-dependent geometry becomes a solver input, so one generated
        # artefact serves every person. Defaults come from the model passed in,
        # so constructing on a calibrated model behaves exactly as before.
        (self._cmodel, self._p_sym, self._p_value,
         self._joint_ids, self._frame_ids) = ocp_model.parameterize(
            self._pin_model, self._keys_to_track)
        # The joint limits are a solver input too, so a lock needs no regeneration.
        self._lower, self._upper = self._joint_limits(self._pin_model)

        self._ocp_func_cache = None
        if code != 'c':
            self._ocp_func_cache = self.create_ocp()

    @property
    def _ocp_func(self):
        """The CasADi OCP, built on first use.

        In ``code='c'`` mode the compiled library is used instead, so building
        this would be seconds of wasted work at every startup.
        """
        if self._ocp_func_cache is None:
            self._ocp_func_cache = self.create_ocp()
        return self._ocp_func_cache

    @property
    def n_params(self):
        """Size of the geometry parameter vector."""
        return int(self._p_sym.shape[0])

    @property
    def markers(self):
        """The markers the OCP is built for, in the order of its measurements."""
        return list(self._keys_to_track)

    def set_tracked_markers(self, markers):
        """Fit only ``markers``, weighting the OCP's other markers out, with no regeneration."""
        self._marker_weights = _marker_weights(self._keys_to_track, markers)

    def set_model_params(self, calibrated_model):
        """Point the solver at a newly calibrated subject, with no regeneration.

        Extraction order is fixed by the id lists produced when the OCP was
        parameterized, so this cannot drift from what was generated. The joint
        limits, locked joints included, are taken from the same model.
        """
        self._p_value = ocp_model.extract_params(
            calibrated_model, self._joint_ids, self._frame_ids)
        self._lower, self._upper = self._joint_limits(calibrated_model)
        return self._p_value

    def _joint_limits(self, pin_model):
        """Position limits of the bounded coordinates: all of q past the freeflyer."""
        start = 7 if self._with_freeflyer else 0
        return (np.array(pin_model.lowerPositionLimit[start:self._nq]),
                np.array(pin_model.upperPositionLimit[start:self._nq]))

    def describe(self, dt=None):
        """What this OCP bakes in, for the manifest.

        ``dt`` is deliberately not recorded: it is an ``opti.parameter()`` handed
        to ``to_function``, so the compiled artefact is valid at any timestep.
        The argument is accepted and ignored so both backends share a signature.
        """
        return ocp_model.describe(self._pin_model, self._keys_to_track, self._N,
                                  None, self._with_freeflyer,
                                  self._joint_ids, self._frame_ids,
                                  solver_options=self._solver_options)

    def create_ocp(self):
        """Build the moving-horizon problem as a CasADi function, solved by fatrop."""
        ##### CASADI SYMBOLICS #####
        cmodel = self._cmodel
        cdata = cmodel.createData()

        cx = casadi.SX.sym('cx', self._nq+self._nv) # States
        cu = casadi.SX.sym('cu', self._nv) # Controls
        cdt = casadi.SX.sym('cdt') # Time step

        ### Define the constraints functions
        ## Define the dynamics function
        # Define the integrate function
        integrate = casadi.Function('integrate', [cx, cdt], [cpin.integrate(cmodel, cx[:self._nq], cx[self._nq:]*cdt)])
        # Euler integration
        qnext=integrate(cx,cdt)
        dqnext=cx[self._nq:]+cu*cdt
        xnext = casadi.vertcat(qnext,dqnext)
        dyn_fun = casadi.Function('dyn', [cx, cu, cdt], [xnext])

        ### Define the cost function
        ## Define the markers_est function
        # Perform forward kinematics
        cpin.framesForwardKinematics(cmodel, cdata, cx[:self._nq])
        # Initialize the markers_est list
        markers_est = []
        # Get the frame indices for the keys to track
        frame_indices = [cmodel.getFrameId(key) for key in self._keys_to_track]
        # Extract the translation of each frame and concatenate
        for index_mk in frame_indices:
            if index_mk < len(self._pin_model.frames.tolist()):  # Check that the frame is in the model
                markers_est = casadi.horzcat(markers_est, cdata.oMf[index_mk].translation)  # Concatenate the markers positions, size (3 x Nb of markers)
        # Create a CasADi function for the estimated markers. It takes the
        # geometry parameters as a second input, which is what makes the
        # generated code reusable across subjects.
        fmarkers_est = casadi.Function('markers_est', [cx, self._p_sym], [casadi.reshape(markers_est, len(self._keys_to_track) * 3, 1)])  # reorganize the markers as [x0, y0, z0, ..., xi, yi, zi, ..., xN, yN, zN]^T, size (3*Nb x 1 of markers)

        ##### OPTI FRAMEWORK #####
        opti = casadi.Opti()

        ### Define ocp parameters input
        # Time parameters
        dt = opti.parameter()

        # Measure parameter
        marker_meas = opti.parameter(len(self._keys_to_track)*3, self._N)
        # One weight per marker: 0 leaves a marker out of the fit, so that one
        # generated function serves any subset (set_tracked_markers).
        marker_weights = opti.parameter(len(self._keys_to_track))

        # Cost parameters
        X0 = opti.parameter(self._nx)
        cost_weights =  opti.parameter(3)

        # Subject geometry (segment lengths + marker offsets), constant over the
        # horizon: one column per node so it maps alongside the states.
        geom = opti.parameter(self.n_params)

        # Joint limits of q past the freeflyer, inputs rather than constants so
        # that one generated function serves locked joints too.
        start = 7 if self._with_freeflyer else 0
        lower = opti.parameter(self._nq - start)
        upper = opti.parameter(self._nq - start)

        X = []
        U = []

        for k in range(self._N):
            X.append(opti.variable(self._nx))
            U.append(opti.variable(self._nu))

        # Constraints 
        for k in range(self._N):
            if k != self._N-1:
                # Euler integration
                xkp1 = dyn_fun(X[k],U[k],dt)

                # Multiple shooting gap-closing constraint
                opti.subject_to(X[k+1]==xkp1)
                
            # Set the constraint for the joint limits
            for i in range(start, self._nq):
                opti.subject_to(opti.bounded(lower[i - start], X[k][i], upper[i - start]))

        X = casadi.hcat(X)
        U = casadi.hcat(U)
        
        # Cost function 
        cost = 0
        # Markers tracking, each marker's residual (x, y, z) weighted by its weight
        residual = marker_meas-fmarkers_est.map(self._N)(X, casadi.repmat(geom, 1, self._N))
        row_weights = casadi.repmat(casadi.kron(marker_weights, casadi.DM.ones(3)), 1, self._N)
        cost += cost_weights[0]*casadi.sum1(casadi.sum2(row_weights * residual**2))
        # State regul
        cost += cost_weights[1]*casadi.sumsqr(X-X0)
        # Control regul
        cost += cost_weights[2]*casadi.sumsqr(U)
        
        opti.minimize(cost)

        ### Define the solver
        options = {}
        options["verbose_init"] = False
        options["verbose"] = False
        options["print_time"] = False
        options["expand"] = True
        # Baked into the generated function, so a change means rebuilding.
        options["fatrop"] = dict(self._solver_options)
        options["structure_detection"] = "auto"
        options["debug"] = False

        opti.solver('fatrop', options)

        ocp_func = opti.to_function('ocp', [X, U, marker_meas, X0, cost_weights, dt, geom, lower, upper, marker_weights], [X, U], self.INPUT_NAMES, ['Xout', 'Uout'])
        return ocp_func
        
    # Generated-code artefact names, inside the backend's artifact directory.
    C_SOURCE = "ocp.c"
    C_LIBRARY = "ocp_O3.so"

    def library_path(self):
        """Where the compiled OCP for this backend lives."""
        return os.path.join(self._export_dir, self.C_LIBRARY)

    def compile_Ccode(self, export_dir: str = None):
        """Generate and compile the OCP to a shared library.

        Written into the backend artifact directory rather than the working
        directory: the previous behaviour emitted ``ocp_O3.so`` wherever the
        process happened to be launched, so the compiled solver was found or not
        depending on the caller's cwd.
        """
        target_dir = export_dir or self._export_dir
        os.makedirs(target_dir, exist_ok=True)
        cwd = os.getcwd()
        try:
            # casadi's generate() writes relative to the working directory.
            os.chdir(target_dir)
            cname = self._ocp_func.generate(
                self.C_SOURCE, {"with_header": False, "main": True})
        finally:
            os.chdir(cwd)

        source = os.path.join(target_dir, cname)
        library = os.path.join(target_dir, self.C_LIBRARY)
        cmd = ["gcc", "-fPIC", "-shared", "-O3", source, "-o", library,
               "-lfatrop", "-lblasfeo", "-lm"]
        # Checked, unlike the previous os.system call: a failed compile used to
        # print a timing and carry on, failing later inside casadi.external.
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                "Compiling the fatrop OCP failed:\n"
                f"  {' '.join(cmd)}\n{result.stderr.strip()}")
        return library

    def solve(self, X: np.ndarray, U: np.ndarray, marker_meas: np.ndarray, X0: np.ndarray, cost_weights: np.ndarray, dt: float):
        """Solve the window, warm-started from the previous solution.

        Args:
            X, U: states ``[q; dq]`` and controls ``ddq`` of the window, as the
                previous solve returned them.
            marker_meas: the landmarks of the window's frames.
            X0: the previous newest state, which the window is kept close to.
            cost_weights: weights of the landmark, state and control costs.
            dt: time step (s).

        Returns:
            tuple: the solved ``(X, U)``; the newest configuration is the last
            node of ``X``.
        """
        if self._code == 'c':
            ocp_fun = self.load_compiled()
        elif self._code == 'python':
            ocp_fun = self._ocp_func
        else:
            raise ValueError(f"ik_code should be 'c' or 'python', got {self._code!r}")

        X, U = ocp_fun(X, U, marker_meas, X0, cost_weights, dt, self._p_value,
                       self._lower, self._upper, self._marker_weights)
        return X, U

    def load_compiled(self):
        """The compiled OCP, loaded once; refused if its inputs are not those solve passes.

        A library generated from an earlier formulation would otherwise load,
        then fail at the first frame. The pipeline calls this when it builds
        the solver, so such a library falls back to the Python OCP instead.
        """
        if self._compiled is None:
            library = self.library_path()
            if not os.path.isfile(library):
                raise FileNotFoundError(
                    f"No compiled fatrop OCP at {library}. Generate it with:\n"
                    "  python3 scripts/python/core/run_ocp_codegen.py --backend fatrop")
            compiled = casadi.external('ocp', library)
            if list(compiled.name_in()) != self.INPUT_NAMES:
                raise RuntimeError(
                    f"the compiled fatrop OCP at {library} takes {list(compiled.name_in())} "
                    f"but this code passes {self.INPUT_NAMES}. Regenerate it with:\n"
                    "  python3 scripts/python/core/run_ocp_codegen.py --backend fatrop")
            self._compiled = compiled
        return self._compiled


class RT_SWIKA_ACADOS:
    """Acados backend for the sliding-window MHE IK, reproducing RT_SWIKA_FATROP exactly.

    This solves the *same* optimization problem as :class:`RT_SWIKA_FATROP` (the validated
    fatrop reference); acados is used purely as a faster, code-generated solver.
    The ``solve()`` signature is identical to ``RT_SWIKA_FATROP.solve()`` so the two are
    interchangeable behind a simple backend ``if`` switch in the caller.

    Problem over ``N`` nodes ``k = 0 .. N-1`` (RT_SWIKA_FATROP's ``N`` counts *nodes*):

        variables : x_k = [q_k; dq_k] (nx),  u_k = ddq_k (nu)
        dynamics  : x_{k+1} = [ integrate(q_k, dq_k*dt) ; dq_k + u_k*dt ]  (Euler, DISCRETE)
        cost      : sum_k  w0 sum_i m_i ||marker_i(q_k) - meas_ik||^2
                          + w1 ||x_k - X0||^2          (soft arrival, every node)
                          + w2 ||u_k||^2
                    m_i = 1 for a tracked marker, 0 for one weighted out
                    (set_tracked_markers)
        bounds    : lower <= q_k[7:] <= upper          (freeflyer skipped)
        output    : q at the most-recent node (k = N-1)

    Notes:
      * Arrival cost is *soft* (``w1 ||x_k - X0||^2`` with ``X0`` = previous newest
        estimate), exactly as RT_SWIKA_FATROP -- there is NO hard clamp on ``x_0``.
      * Acados counts *intervals* (``N_horizon``), so ``N_horizon = N - 1`` to obtain
        the same ``N`` nodes and ``N`` tracked measurements as RT_SWIKA_FATROP.
      * The subject's geometry (joint placements and landmark offsets) is a
        solver parameter, so one generated solver serves every person:
        :meth:`set_model_params` points it at a newly calibrated one, with no
        recompilation. ``build=True`` (default) generates and compiles the code;
        ``build=False`` reuses what ``run_ocp_codegen.py`` generated in
        ``export_dir``, after checking it still matches the configuration.
      * Requires ``ACADOS_SOURCE_DIR`` to point at the acados install (set it in the
        environment, or pass ``acados_source_dir=...``).
    """

    #: Solver settings baked into the generated code. Overridable so different
    #: speed/accuracy profiles can be generated and compared; whatever is used
    #: goes into the artefact's fingerprint, so a profile change is caught rather
    #: than silently reusing the wrong .so.
    DEFAULT_SOLVER_OPTIONS = {
        "qp_solver": "PARTIAL_CONDENSING_HPIPM",
        "hessian_approx": "GAUSS_NEWTON",
        "integrator_type": "DISCRETE",
        "nlp_solver_type": "SQP",
        "nlp_solver_max_iter": 50,
        "qp_solver_iter_max": 100,
        "tol": 1e-4,
        "globalization": "MERIT_BACKTRACKING",
    }

    def __init__(self, pin_model: pin.Model, keys_to_track: List, N: int, dt: float,
                 dict_dof_to_keypoints: Dict = None, with_freeflyer: bool = True,
                 build: bool = True,
                 export_dir: str = None, acados_source_dir: str = None,
                 max_iter: int = None, solver_options: Dict = None) -> None:
        if AcadosOcpSolver is None:
            raise ImportError(
                "The acados MHE backend was selected but 'acados_template' is not "
                "installed. Install acados (https://docs.acados.org) or set "
                "mhe_backend='fatrop'.")
        if N < 2:
            raise ValueError(f"RT_SWIKA_ACADOS requires N >= 2 (got {N})")
        self._pin_model = pin_model
        self._nq = pin_model.nq
        self._nv = pin_model.nv
        self._nx = self._nq + self._nv
        self._nu = self._nv
        self._with_freeflyer = with_freeflyer
        self._N = N            # number of nodes (RT_SWIKA_FATROP convention)
        self._Nh = N - 1       # acados horizon (number of intervals)
        self._dt = float(dt)   # baked into the discrete dynamics at codegen time
        self._keys_to_track = keys_to_track
        self._n_markers = len(keys_to_track)
        self._nmc = 3 * self._n_markers
        # Set into the weight matrix at runtime, so a subset needs no regeneration.
        self._marker_weights = np.ones(self._n_markers)
        self._max_iter = max_iter  # folded into _solver_options below, so it is fingerprinted
        self._dict_dof_to_keypoints = dict_dof_to_keypoints

        # Subject-dependent geometry becomes a solver parameter, so one generated
        # artefact serves every person. Defaults come from the model passed in, so
        # constructing on a calibrated model behaves exactly as before.
        (self._cmodel, self._p_sym, self._p_value,
         self._joint_ids, self._frame_ids) = ocp_model.parameterize(
            self._pin_model, self._keys_to_track)
        self._cdata = self._cmodel.createData()
        self._prebuilt = not build
        self._params_set = False
        self._solver_options = dict(self.DEFAULT_SOLVER_OPTIONS)
        if solver_options:
            self._solver_options.update(solver_options)
        # Baked into the generated code, so it belongs in the fingerprint.
        if max_iter is not None:
            self._solver_options["nlp_solver_max_iter"] = max_iter

        if acados_source_dir:
            os.environ["ACADOS_SOURCE_DIR"] = str(acados_source_dir)
        self._export_dir = export_dir or ocp_model.backend_dir("acados", horizon=N)
        os.makedirs(self._export_dir, exist_ok=True)

        # The generated identity must cover everything baked in. It previously
        # keyed on nq and N only, so changing dt or the tracked marker set reused
        # an artefact built for something else -- silently, since solve()'s dt
        # guard compares against the constructor argument, never against what was
        # generated.
        self._description = ocp_model.describe(
            self._pin_model, self._keys_to_track, N, self._dt, with_freeflyer,
            self._joint_ids, self._frame_ids,
            solver_options=self._solver_options)
        self._fingerprint = ocp_model.fingerprint(self._description)
        self._json_path = os.path.join(
            self._export_dir, f"acados_ocp_ik_{self._fingerprint[:12]}.json")
        if self._prebuilt:
            ocp_model.check_manifest(self._export_dir, self._description, "acados")

        self._w_cache = None   # last cost_weights, to skip redundant W updates
        self._ocp_solver = self._create_ocp_solver(build=build)
        self._set_joint_limits(self._pin_model)

    @property
    def n_params(self):
        """Size of the geometry parameter vector."""
        return int(self._p_sym.shape[0])

    @property
    def markers(self):
        """The markers the OCP is built for, in the order of its measurements."""
        return list(self._keys_to_track)

    def set_tracked_markers(self, markers):
        """Fit only ``markers``, weighting the OCP's other markers out, with no recompile.

        The weight matrix is set at every solve that changes it, so the next
        solve applies the subset.
        """
        self._marker_weights = _marker_weights(self._keys_to_track, markers)
        self._w_cache = None

    def set_model_params(self, calibrated_model):
        """Point the solver at a newly calibrated subject, with no recompile.

        Geometry is constant over the horizon, so the same vector goes to every
        stage. Costs ~0.04 ms against the 20-40 s a regeneration would take.
        The joint limits, locked joints included, are taken from the same model.
        """
        self._p_value = ocp_model.extract_params(
            calibrated_model, self._joint_ids, self._frame_ids)
        for k in range(self._N):
            self._ocp_solver.set(k, "p", self._p_value)
        self._set_joint_limits(calibrated_model)
        # Clear the iterate and the duals. acados carries internal state between
        # solves (that is what makes warm starting work), so without this the
        # first frames after a subject change are pulled by the previous
        # subject's solution -- measured as up to 6e-2 rad of disagreement
        # against a freshly built solver.
        self._ocp_solver.reset()
        self._params_set = True
        return self._p_value

    def _set_joint_limits(self, pin_model):
        """Bound the joint-limit constraint of _create_ocp_solver by the model's limits.

        q past the freeflyer, on stages 1 to N-1, the last one terminal: acados
        does not copy path constraints to stage 0, which has none.
        """
        start = 7 if self._with_freeflyer else 0
        if self._nq == start:
            return
        lower = np.array(pin_model.lowerPositionLimit[start:self._nq])
        upper = np.array(pin_model.upperPositionLimit[start:self._nq])
        for k in range(1, self._N):
            self._ocp_solver.constraints_set(k, "lh", lower)
            self._ocp_solver.constraints_set(k, "uh", upper)

    def describe(self, dt=None):
        """What this OCP bakes in, for the manifest."""
        return dict(self._description)

    def _build_marker_fk_expr(self, cq):
        """CasADi expression of stacked marker positions [x0,y0,z0, x1,...] for q."""
        return ocp_model.marker_fk_expr(self._cmodel, cq, self._frame_ids)

    @staticmethod
    def _build_block_weight(w_markers, w_state, w_control, nmc, nx, nu, terminal=False,
                            marker_weights=None):
        """Block-diagonal NONLINEAR_LS weight reproducing RT_SWIKA_FATROP's cost.

        Residual ordering is [markers, state, control] (no control at terminal),
        mapping directly to RT_SWIKA_FATROP's ``cost_weights`` = [w0, w1, w2]:
          - w_markers (w0): ``||markers(q) - meas||^2``, each marker's three
            rows scaled by its entry of ``marker_weights`` (all 1 when None)
          - w_state   (w1): ``||x - X0||^2``  (full state, q and dq)
          - w_control (w2): ``||u||^2``
        """
        rows = (np.ones(nmc) if marker_weights is None
                else np.repeat(np.asarray(marker_weights, dtype=float), 3))
        if terminal:
            ny = nmc + nx
            W = np.zeros((ny, ny))
            W[:nmc, :nmc] = w_markers * np.diag(rows)
            W[nmc:nmc + nx, nmc:nmc + nx] = w_state * np.eye(nx)
            return W
        ny = nmc + nx + nu
        W = np.zeros((ny, ny))
        W[:nmc, :nmc] = w_markers * np.diag(rows)
        W[nmc:nmc + nx, nmc:nmc + nx] = w_state * np.eye(nx)
        W[nmc + nx:, nmc + nx:] = w_control * np.eye(nu)
        return W

    def _create_ocp_solver(self, build: bool):
        if "ACADOS_SOURCE_DIR" not in os.environ:
            raise EnvironmentError(
                "ACADOS_SOURCE_DIR is not set. Point it at your acados install "
                "(export ACADOS_SOURCE_DIR=/path/to/acados, or pass "
                "acados_source_dir=...) before constructing RT_SWIKA_ACADOS.")

        nmc, nx, nu = self._nmc, self._nx, self._nu

        # ── CasADi symbolics ──
        cx = casadi.SX.sym("x", nx)
        cu = casadi.SX.sym("u", nu)
        cq = cx[:self._nq]
        cdq = cx[self._nq:]

        # Discrete Euler dynamics (identical to RT_SWIKA_FATROP)
        q_next = cpin.integrate(self._cmodel, cq, cdq * self._dt)
        dq_next = cdq + cu * self._dt
        x_next = casadi.vertcat(q_next, dq_next)

        markers_expr = self._build_marker_fk_expr(cq)

        # ── Acados model ──
        model = AcadosModel()
        model.name = f"rt_swika_acados_{self._fingerprint[:12]}"
        model.x = cx
        model.u = cu
        model.disc_dyn_expr = x_next
        # NONLINEAR_LS residuals: stage [markers(q), x, u], terminal [markers(q), x]
        model.cost_y_expr = casadi.vertcat(markers_expr, cx, cu)
        model.cost_y_expr_e = casadi.vertcat(markers_expr, cx)
        # Geometry parameters. They are constants, not decision variables, so
        # they add no QP work: measured +2.2% on solve time.
        model.p = self._p_sym

        # ── Acados OCP ──
        ocp = AcadosOcp()
        ocp.model = model
        ocp.solver_options.N_horizon = self._Nh
        ocp.solver_options.tf = self._Nh * self._dt

        # Cost: weights here are placeholders; real values set per-solve from
        # cost_weights so the runtime interface matches RT_SWIKA_FATROP.solve().
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.cost.W = self._build_block_weight(1.0, 1e-3, 1e-5, nmc, nx, nu)
        ocp.cost.W_e = self._build_block_weight(1.0, 1e-3, 1e-5, nmc, nx, nu, terminal=True)
        ocp.cost.yref = np.zeros(nmc + nx + nu)
        ocp.cost.yref_e = np.zeros(nmc + nx)

        # Joint limits on q (freeflyer 0..6 skipped), at stage and terminal nodes.
        # Their values are set at runtime (_set_joint_limits), from the model the
        # solver serves, so they stay out of the generated code: acados names the
        # compiled solver after a hash that includes these bounds, and a locked
        # joint would otherwise look for a solver never generated. Placeholders,
        # wider than any joint range, stand in until then.
        q_con = cx[7:self._nq] if self._with_freeflyer else cx[:self._nq]
        hi = np.full(q_con.shape[0], 2 * np.pi)
        lo = -hi
        if q_con.shape[0] > 0:
            model.con_h_expr = q_con
            ocp.constraints.lh = lo
            ocp.constraints.uh = hi
            model.con_h_expr_e = q_con
            ocp.constraints.lh_e = lo
            ocp.constraints.uh_e = hi

        # NOTE: ocp.constraints.x0 is intentionally NOT set -> the arrival cost
        # stays soft (w1 ||x_0 - X0||^2), matching RT_SWIKA_FATROP (no hard clamp).

        # Baked at code generation: nlp_solver_type, qp_solver and globalization
        # all shape the generated C, so changing them means regenerating. They
        # are therefore part of the artefact's identity (see _description).
        for name, value in self._solver_options.items():
            setattr(ocp.solver_options, name, value)

        ocp.parameter_values = self._p_value
        ocp.code_export_directory = self._export_dir
        # acados' own reuse check is bypassed when loading: in this version
        # compare_ocp_formulations() crashes on a None field (the JSON round-trip
        # drops `tol`, `qp_tol`, `qp_solver_tol_*`), the crash is swallowed by a
        # bare `except Exception: return False`, and it silently regenerates every
        # time -- which would defeat the whole point of pre-generating. The
        # manifest checked in __init__ already verifies compatibility, and does it
        # against the fields that actually matter.
        solver = AcadosOcpSolver(ocp, json_file=self._json_path,
                                 generate=build, build=build,
                                 check_reuse_possible=build)
        if build:
            ocp_model.write_manifest(self._export_dir, self._description, "acados")
        return solver

    def solve(self, X: np.ndarray, U: np.ndarray, marker_meas: np.ndarray,
              X0: np.ndarray, cost_weights, dt: float):
        """Drop-in replacement for ``RT_SWIKA_FATROP.solve`` (identical I/O).

        Args:
            X: warm-start states, shape (nx, N).
            U: warm-start controls, shape (nu, N) (last column ignored / returned 0).
            marker_meas: measurements, shape (3*n_markers, N); column k -> node k.
            X0: arrival/regularization anchor (previous newest estimate), shape (nx,).
            cost_weights: [w_markers, w_state, w_control].
            dt: must equal the dt the solver was generated with (baked at codegen).

        Returns:
            (X_out, U_out): optimized trajectory, shapes (nx, N) and (nu, N).
            The current estimate is ``X_out[:nq, -1]``.
        """
        X = np.asarray(X, dtype=float)
        U = np.asarray(U, dtype=float)
        marker_meas = np.asarray(marker_meas, dtype=float)
        X0 = np.asarray(X0, dtype=float).flatten()

        if self._prebuilt and not self._params_set:
            raise RuntimeError(
                "This acados solver was loaded from generated code, so its "
                "parameters still hold the structural seed's geometry. Call "
                "set_model_params(calibrated_model) after calibration -- "
                "otherwise it silently solves for another skeleton.")

        if abs(float(dt) - self._dt) > 1e-9:
            raise ValueError(
                f"RT_SWIKA_ACADOS was code-generated with dt={self._dt} but solve() "
                f"received dt={dt}. dt is baked into the discrete dynamics; rebuild "
                f"the solver to use a different dt.")

        w = np.asarray(cost_weights, dtype=float).flatten()
        w0, w1, w2 = w[0], w[1], w[2]

        # Update cost weights only when they change (constant in the pipeline);
        # set_tracked_markers clears the cache.
        if self._w_cache is None or not np.array_equal(w, self._w_cache):
            W = self._build_block_weight(w0, w1, w2, self._nmc, self._nx, self._nu,
                                         marker_weights=self._marker_weights)
            W_e = self._build_block_weight(w0, w1, w2, self._nmc, self._nx, self._nu,
                                           terminal=True,
                                           marker_weights=self._marker_weights)
            for k in range(self._Nh):
                self._ocp_solver.cost_set(k, "W", W)
            self._ocp_solver.cost_set(self._Nh, "W", W_e)
            self._w_cache = w.copy()

        # Warm start from the incoming trajectory (pipeline carries previous solution).
        for k in range(self._N):
            self._ocp_solver.set(k, "x", np.ascontiguousarray(X[:, k]))
        for k in range(self._Nh):
            self._ocp_solver.set(k, "u", np.ascontiguousarray(U[:, k]))

        # References: per-node marker target + soft state anchor X0 (+ zero ctrl ref).
        zeros_u = np.zeros(self._nu)
        for k in range(self._Nh):
            yref_k = np.concatenate([marker_meas[:, k], X0, zeros_u])
            self._ocp_solver.cost_set(k, "yref", yref_k)
        yref_e = np.concatenate([marker_meas[:, self._N - 1], X0])
        self._ocp_solver.cost_set(self._Nh, "yref", yref_e)

        self._ocp_solver.solve()  # status 0=success, 2=max_iter (best iterate usable)

        X_out = np.zeros((self._nx, self._N))
        U_out = np.zeros((self._nu, self._N))
        for k in range(self._N):
            X_out[:, k] = self._ocp_solver.get(k, "x")
        for k in range(self._Nh):
            U_out[:, k] = self._ocp_solver.get(k, "u")
        # U_out[:, -1] stays 0: RT_SWIKA_FATROP's terminal control is an unused free var.
        return X_out, U_out