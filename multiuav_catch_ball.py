import casadi as ca
import rockit as r
import numpy as np
import scipy.spatial as sp
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

g = 9.81

# Parameters
m_d = 2.0          # drone mass (kg)
m_b = 0.6          # basket mass (kg)
m_o = 0.2         # ball mass (kg)

k  = 39.4939967    # cable spring coefficient
c  = -1.54306249   # cable damping coefficient
l0 = 1.348774      # cable natural length

# Hyperparameters
dt1guess = 1
dt2guess = 3
t1_guess = dt1guess
t2_guess = t1_guess + dt2guess
w_u = 10               # weight on thrust magnitude in cost function
w_v = 1000             # weight on relative velocity magnitude in cost function

# Simulation parameters
N1 = 30     # phase 1 sampled points
N2 = 15     # phase 2 sampled points

# Initial & terminal conditions
h0 = 0.3                   # initial altitude of basket
alpha0 = np.deg2rad(20)    # initial cable angle from vertical

tau_0 = m_b*g / (2*ca.cos(alpha0))
L0    = l0 + tau_0 / k
u1_0  = ca.vertcat(0,  tau_0*ca.sin(alpha0), -(m_d*g + tau_0*ca.cos(alpha0)))
u2_0  = ca.vertcat(0, -tau_0*ca.sin(alpha0), -(m_d*g + tau_0*ca.cos(alpha0)))

p1_0 = ca.vertcat(0,  L0*ca.sin(alpha0), -(h0+L0*ca.cos(alpha0)))
p2_0 = ca.vertcat(0, -L0*ca.sin(alpha0), -(h0+L0*ca.cos(alpha0)))
pb_0 = ca.vertcat(0, 0, -h0)
po_0 = ca.vertcat(-5, 0, -3)

v1_0 = ca.vertcat(0, 0, 0)
v2_0 = ca.vertcat(0, 0, 0)
vb_0 = ca.vertcat(0, 0, 0)
vo_0 = ca.vertcat(4, 0, -5)

a1_0 = ca.vertcat(0, 0, 0)
a2_0 = ca.vertcat(0, 0, 0)

v1_f = ca.vertcat(0, 0, 0)
v2_f = ca.vertcat(0, 0, 0)
vb_f = ca.vertcat(0, 0, 0)

a1_f = ca.vertcat(0, 0, 0)
a2_f = ca.vertcat(0, 0, 0)
ab_f = ca.vertcat(0, 0, 0)

# Control constraints parameters
theta_max = np.deg2rad(60)             # thrust tilt from -e_z
rho_min = 5                            # min drone thrust magnitude [N]
rho_max = 52                           # max drone thrust magnitude [N]
rhodot_min = -200                      # min rate of change of thrust magnitude [N/s]
rhodot_max =  300                      # max rate of change of thrust magnitude [N/s]

# Path constraints parameters
beta_max = np.deg2rad(37)  # cable tilt from +e_z
d_min = 0.5                # minimum UAV-UAV distance [m]
h_min = 1.0                # minimum UAV altitude [m]
h_max = 2.9                # max height of flight space [m]
tau_min = 0.1              # minimum tension [N]
eps_catch = 0.01           # catch tolerance [m^2]

v_poly = np.array([
    [-0.7911, -2.031],
    [-1.378,  -0.838],
    [-1.532,   0.574],
    [-1.284,   1.881],
    [-0.184,   2.429],
    [ 1.021,   2.035],
    [ 1.470,   0.834],
    [ 1.379,  -0.805],
    [ 0.952,  -2.026],
])

hull = sp.ConvexHull(v_poly)    # feasible flight space: intersection of halfspaces A
A = hull.equations[:, :2]
b = -hull.equations[:, 2]

def create_stage(ocp, t0, tf, m_d, m_l, N, A, b, catch =False):
    '''account
    Create a rockit.stage object with system dynamics, control constraints and
    path constraints for this specific stage.
    '''
    # TODO: After successful solving of the problem, do a parametric study for the problem
    stage = ocp.stage(t0=t0, T=tf)

    # States
    p1 = stage.state(3)
    v1 = stage.state(3)
    p2 = stage.state(3)
    v2 = stage.state(3)
    pb = stage.state(3)
    vb = stage.state(3)
    # Control inputs
    u1 = stage.control(3)           # drone 1 thrust vector
    u2 = stage.control(3)           # drone 2 thrust vector
    # Parameters
    md = stage.parameter()
    ml = stage.parameter()
    stage.set_value(md,m_d)
    stage.set_value(ml,m_l)

    # Dynamics
    ez = ca.DM([0, 0, 1])
    l1 = pb - p1
    l2 = pb - p2
    e1 = l1 / ca.norm_2(l1)
    e2 = l2 / ca.norm_2(l2)
    tau1 = k * (ca.norm_2(l1) - l0) + c * ca.dot(e1,vb-v1)
    tau2 = k * (ca.norm_2(l2) - l0) + c * ca.dot(e2,vb-v2)
    T1 = tau1 * e1
    T2 = tau2 * e2
    a1 = (md*g*ez + T1 + u1)/md
    a2 = (md*g*ez + T2 + u2)/md
    ab = (ml*g*ez - T1 - T2)/ml

    stage.set_der(p1, v1)
    stage.set_der(p2, v2)
    stage.set_der(v1, a1)
    stage.set_der(v2, a2)
    stage.set_der(pb, vb)
    stage.set_der(vb, ab)

    # Control constraints
    dt = stage.T / N
    stage.subject_to(rho_min <= (ca.norm_2(u1) <= rho_max))                # thrust magnitude constraint
    stage.subject_to(rho_min <= (ca.norm_2(u2) <= rho_max))                # thrust magnitude constraint
    stage.subject_to(ca.dot(-ez,u1) >= ca.norm_2(u1) * ca.cos(theta_max))  # thrust tilt angle constraint
    stage.subject_to(ca.dot(-ez,u2) >= ca.norm_2(u2) * ca.cos(theta_max))  # thrust tilt angle constraint
    # thrust magnitude rate of change constraint
    stage.subject_to(rhodot_min * dt <= ((ca.norm_2(stage.next(u1)) - ca.norm_2(u1)) <= rhodot_max * dt))
    stage.subject_to(rhodot_min * dt <= ((ca.norm_2(stage.next(u2)) - ca.norm_2(u2)) <= rhodot_max * dt))

    # Path constraints
    stage.subject_to(ca.mtimes(A,p1[:2]) <= b)                              # feasible flight space
    stage.subject_to(ca.mtimes(A,p2[:2]) <= b)                              # feasible flight space
    stage.subject_to(ca.mtimes(A,pb[:2]) <= b)                              # feasible flight space
    stage.subject_to(-p1[2] <= h_max)                                       # max height of flight space
    stage.subject_to(-p2[2] <= h_max)                                       # max height of flight space
    stage.subject_to(-pb[2] <= h_max)                                       # max height of flight space
    stage.subject_to(-p1[2] >= h_min)                                       # min altitude
    stage.subject_to(-p2[2] >= h_min)                                       # min altitude
    stage.subject_to(-pb[2] >= 0)                                           # physical constraint ( floor )
    stage.subject_to(ca.sumsqr(p1[:2] - p2[:2]) >= d_min**2)                # min distance between drones
    stage.subject_to(ca.norm_2(l1) - l0 <= 0.6,grid='control')
    stage.subject_to(ca.norm_2(l2) - l0 <= 0.6,grid='control')
    stage.subject_to(tau1 >= tau_min)                                       # positive tension
    stage.subject_to(tau2 >= tau_min)                                       # positive tension
    # TODO: Take into account that tension tilt constraint should be with z-axis in body-frame.
    # Here it works since its a point mass and no attitude is considered.
    stage.subject_to(ca.dot(ez,T1) >= ca.norm_2(T1) * ca.cos(beta_max))     # tension tilt angle
    stage.subject_to(ca.dot(ez,T2) >= ca.norm_2(T2) * ca.cos(beta_max))     # tension tilt angle

    po = vo = None
    if catch:
        # object states
        po = stage.state(3)
        vo = stage.state(3)

        # object dynamics
        ao = g*ez
        stage.set_der(po, vo)
        stage.set_der(vo, ao)

    # Method
    #stage.method(r.MultipleShooting(N=N, M=2, intg='rk'))
    stage.method(r.DirectCollocation(N=N, M=2, degree=3, scheme='radau'))

    return dict(stage=stage, ml=ml, p1=p1, p2=p2, pb=pb, po=po, v1=v1, v2=v2,
                vb=vb,vo=vo, a1=a1, a2=a2, ab=ab, u1=u1, u2=u2, tau1=tau1, tau2=tau2)

def link_stages(ocp, s1, s2):
    '''Define the continuity constraints to end time and states of stage1 and the
    initial time and state of stage2 to link them together.
    '''
    stage1 = s1['stage']
    stage2 = s2['stage']
    ocp.subject_to(stage1.tf == stage2.t0)
    for key in ('p1', 'v1', 'p2', 'v2', 'pb'):
        ocp.subject_to(stage2.at_t0(s2[key]) == stage1.at_tf(s1[key]))
    ocp.subject_to(stage2.at_t0(s2['vb']) == stage1.at_tf(m_b*s1['vb']) + m_o*stage1.at_tf(s1['vo']) / (m_b+m_o))

# Main - setting up the OCP
ocp = r.Ocp()

# Stage 1 - Approach and Catch
s1 = create_stage(ocp, t0=0, tf=r.FreeTime(t1_guess),m_d=m_d, m_l=m_b, N=N1, A=A, b=b, catch=True)
stage1 = s1['stage']

# Stage 1 - Initial condition constraints
ocp.subject_to(stage1.at_t0(s1['p1']) == p1_0)
ocp.subject_to(stage1.at_t0(s1['p2']) == p2_0)
ocp.subject_to(stage1.at_t0(s1['pb']) == pb_0)
ocp.subject_to(stage1.at_t0(s1['po']) == po_0)
ocp.subject_to(stage1.at_t0(s1['v1']) == v1_0)
ocp.subject_to(stage1.at_t0(s1['v2']) == v2_0)
ocp.subject_to(stage1.at_t0(s1['vb']) == vb_0)
ocp.subject_to(stage1.at_t0(s1['vo']) == vo_0)
ocp.subject_to(stage1.at_t0(s1['a1']) == a1_0)
ocp.subject_to(stage1.at_t0(s1['a2']) == a2_0)

# Stage 1 - Terminal condition
ocp.subject_to(stage1.at_tf(ca.sumsqr(s1['pb']-s1['po'])) <= eps_catch )

# Stage 1 - Cost function
stage1.add_objective(stage1.T)
stage1.add_objective(w_v * stage1.at_tf(ca.sumsqr(s1['vb'] - s1['vo'])))
stage1.add_objective(stage1.integral(w_u * (ca.sumsqr(s1['u1']) + ca.sumsqr(s1['u2']))))

# Stage 2 - Stopping
s2 = create_stage(ocp, t0=r.FreeTime(t1_guess), tf=r.FreeTime(t2_guess),m_d=m_d, m_l=m_b+m_o, N=N2, A=A, b=b)
stage2 = s2['stage']

link_stages(ocp, s1, s2)

# Terminal condition constraints
ocp.subject_to(stage2.at_tf(s2['v1']) == v1_f)
ocp.subject_to(stage2.at_tf(s2['v2']) == v2_f)
ocp.subject_to(stage2.at_tf(s2['vb']) == vb_f)
ocp.subject_to(stage2.at_tf(s2['a1']) == a1_f)
ocp.subject_to(stage2.at_tf(s2['a2']) == a2_f)
ocp.subject_to(stage2.at_tf(s2['ab']) == ab_f)

# Stage 2 - Cost function
stage2.add_objective(stage2.T)
stage2.add_objective(stage2.integral(w_u * (ca.sumsqr(s2['u1']) + ca.sumsqr(s2['u2']))))

# Initial guess
stage1.set_initial(s1['p1'], p1_0)
stage1.set_initial(s1['p2'], p2_0)
stage1.set_initial(s1['pb'], pb_0)
stage1.set_initial(s1['po'], po_0)
stage1.set_initial(s1['vo'], vo_0)
stage1.set_initial(s1['u1'], u1_0)
stage1.set_initial(s1['u2'], u2_0)
stage2.set_initial(s2['p1'], p1_0)
stage2.set_initial(s2['p2'], p2_0)
stage2.set_initial(s2['pb'], pb_0)
stage2.set_initial(s2['u1'], u1_0)
stage2.set_initial(s2['u2'], u2_0)

# Solver options
opts = {"expand": True,
        "verbose": False,
        "print_time": True,
        "error_on_fail": True,
        "ipopt": {"linear_solver": "mumps",  # "ma57" is faster!
                  "max_iter": 1000,
                  'print_level': 5,
                  'sb': 'yes',  # Suppress IPOPT banner
                  'tol': 1e-6,
                  }}
ocp.solver("ipopt", opts)

# Timing: wall-clock stamp at every IPOPT iteration (rockit calls fun(iteration, solution))
iter_stamps = []
ocp.callback(lambda it, sol_it: iter_stamps.append(time.perf_counter()))
t_start = time.perf_counter()

try:
    sol = ocp.solve()
    print(f"T1 = {sol.value(stage1.T):.3f} s, T2 = {sol.value(stage2.T):.3f} s")
except RuntimeError:
    sol = ocp.non_converged_solution
    ocp.show_infeasibilities(1e-6)  # constraints violated by more than 1e-6

# Debugging
ocp.spy()

t_solve = time.perf_counter() - t_start                 # wall time of ocp.solve(): setup + solver

# Computational cost
st   = sol.stats
opti = ocp._method.opti
n_it = st['iter_count']
t_ipopt = st['t_wall_total']                            # solver wall time (includes callbacks)
t_cb    = st.get('t_wall_callback_fun', 0.0)            # time spent in the timing callback itself
t_setup = t_solve - t_ipopt                             # transcription + building/expanding CasADi functions
funcs = [('objective',          'nlp_f'),
         ('constraints',        'nlp_g'),
         ('objective gradient', 'nlp_grad_f'),
         ('constraint Jacobian','nlp_jac_g'),
         ('Lagrangian Hessian', 'nlp_hess_l')]
t_funcs = sum(st.get(f't_wall_{key}', 0.0) for _, key in funcs)
t_ipopt_internal = t_ipopt - t_funcs - t_cb             # IPOPT itself: mainly KKT factorization (MUMPS)

print(f"\nProblem size: {opti.nx} variables, {opti.ng} constraints, {opti.np} parameters")
print(f"Status: {st['return_status']} after {n_it} iterations")
print(f"Wall time  ocp.solve() total: {t_solve:8.3f} s")
print(f"setup (transcription etc.)  : {t_setup:8.3f} s")
print(f"IPOPT                       : {t_ipopt:8.3f} s   (CPU {st['t_proc_total']:.3f} s)")
print(f"per iteration (average)     : {1e3*(t_ipopt - t_cb)/max(n_it, 1):8.2f} ms   (timing callback excluded)")
print(f"\n{'function':<22}{'calls':>7}{'total [s]':>11}{'per call [ms]':>15}{'share':>8}")
for name, key in funcs:
    n, tw = st.get(f'n_call_{key}', 0), st.get(f't_wall_{key}', 0.0)
    if n:
        print(f"{name:<22}{n:>7}{tw:>11.3f}{1e3*tw/n:>15.3f}{100*tw/t_ipopt:>7.1f}%")
print(f"{'IPOPT internal':<22}{'':>7}{t_ipopt_internal:>11.3f}{'':>15}{100*t_ipopt_internal/t_ipopt:>7.1f}%"
      "   (linear solver + line search bookkeeping)")
print(f"{'timing callback':<22}{st.get('n_call_callback_fun', 0):>7}{t_cb:>11.3f}{'':>15}{100*t_cb/t_ipopt:>7.1f}%")

# Per-iteration history: duration (from the callback stamps) and convergence measures (IPOPT)
it_hist = st['iterations']
dt_it = np.diff(iter_stamps) - t_cb/len(iter_stamps)    # duration of iterations 1..n_it [s], callback excluded
k_it  = np.arange(len(it_hist['obj']))                  # iteration index 0..n_it

fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout='constrained')
axs[0].bar(k_it[1:len(dt_it)+1], 1e3*dt_it, width=1.0, color='C0', label='wall time per iteration (timing callback excluded)')
axs[0].set_ylabel('time [ms]')
ax_cum = axs[0].twinx()
ax_cum.plot(k_it[1:len(dt_it)+1], np.cumsum(dt_it), 'k', lw=1, label='cumulative')
ax_cum.set_ylabel('cumulative [s]')
axs[0].legend(loc='upper left', fontsize=8); ax_cum.legend(loc='upper right', fontsize=8)
axs[1].semilogy(k_it, it_hist['inf_pr'], label='primal infeasibility')
axs[1].semilogy(k_it, it_hist['inf_du'], label='dual infeasibility')
axs[1].axhline(opts['ipopt']['tol'], color='r', lw=0.8, label='tol')
axs[1].set_ylabel('infeasibility [-]'); axs[1].legend(fontsize=8)
axs[2].plot(k_it, it_hist['obj'], label='objective')
axs[2].set_ylabel('objective [-]'); axs[2].legend(fontsize=8)
axs[2].set_xlabel('IPOPT iteration')
for ax in axs: ax.grid(True)
fig.suptitle(f"Solver cost: {n_it} iterations, IPOPT {t_ipopt:.2f} s, setup {t_setup:.2f} s")

# Post-processing
COLLOCATION = False     # True for DirectCollocation, False for MultipleShooting
REFINE = 10             # interpolation points per interval
CGRID  = 'integrator_roots' if COLLOCATION else 'control'          # where path constraints are enforced
CNAME  = 'collocation points' if COLLOCATION else 'shooting nodes' # name of those points in labels

def sample(key, grid='integrator', stages=(s1, s2)):
    '''sol(stage).sample of s[key] on each stage, joined in time.'''
    kw = dict(refine=REFINE) if grid == 'integrator' and REFINE else {}
    ts, xs = zip(*[sol(s['stage']).sample(s[key], grid=grid, **kw) for s in stages])
    return np.concatenate(ts), np.concatenate(xs)

def decorate(fig, axs, title):
    '''Catch marker, grid and legend for a column of time plots.'''
    for ax in axs:
        ax.axvline(T1, color='k', ls='--', lw=0.8)
        ax.grid(True)
        ax.legend(fontsize=8, loc='best')
    axs[-1].set_xlabel('t [s]')
    fig.suptitle(title)

T1, T2 = sol.value(stage1.T), sol.value(stage2.T)

for s in (s1, s2):
    s['tau'] = ca.vertcat(s['tau1'], s['tau2'])                    # tensions: explicit functions of the states

alt  = lambda p: -p[:, 2]                                                # NED -> altitude
nrm  = lambda x: np.linalg.norm(x, axis=1)
tilt = lambda p, pb: np.rad2deg(np.arccos((pb[:, 2] - p[:, 2]) / nrm(pb - p)))   # cable angle from vertical
margin = lambda p: np.max(p[:, :2] @ A.T - b, axis=1)                            # flight space: <= 0 inside
col  = {'1': 'C0', '2': 'C1', 'b': 'C2'}                                         # drone 1, drone 2, basket

# Sample
t, p1 = sample('p1')
_, p2 = sample('p2')
_, pb = sample('pb')
_, v1 = sample('v1')
_, v2 = sample('v2')
_, vb = sample('vb')
_, tau= sample('tau')
tau1, tau2 = tau[:, 0], tau[:, 1]
tk,p1k = sample('p1', grid='control')
_, p2k = sample('p2', grid='control')
_, pbk = sample('pb', grid='control')
tu,u1  = sample('u1', grid='control')
_, u2  = sample('u2', grid='control')
tc,p1c = sample('p1', grid=CGRID)                                           # Collecation grid
_, p2c = sample('p2', grid=CGRID)                                           # Collecation grid
_, pbc = sample('pb', grid=CGRID)                                           # Collecation grid
_, tauc= sample('tau',grid=CGRID)                                           # Collecation grid
to,po  = sample('po', stages=(s1,))
_, vo  = sample('vo', stages=(s1,))
_, pb1 = sample('pb', stages=(s1,))
_, vb1 = sample('vb', stages=(s1,))

# Summary: catch = end of stage 1; constraint check on the plotted samples
stretch = [nrm(pb - p) - l0 for p in (p1, p2)]
print(f"T1 = {T1:.3f} s, T2 = {T2:.3f} s")
print(f"catch: |pb - po| = {nrm(pb1 - po)[-1]:.3f} m (max {np.sqrt(eps_catch):.3f} m), "
      f"|vb - vo| = {nrm(vb1 - vo)[-1]:.3f} m/s, basket altitude = {alt(pb1)[-1]:.2f} m")
print(f"min tension: {tauc.min():.3f} N at {CNAME}, {tau.min():.3f} N along the trajectory "
      f"(limit {tau_min} N)")
print(f"max cable tilt: {max(tilt(p1, pb).max(), tilt(p2, pb).max()):.2f} deg "
      f"(limit {np.rad2deg(beta_max):.0f} deg)")
print(f"min basket altitude: {alt(pb).min():.3f} m, cable stretch |l| - l0: "
      f"{min(x.min() for x in stretch):.4f} .. {max(x.max() for x in stretch):.4f} m")
print(f"max flight-space margin: {max(margin(p).max() for p in (p1, p2, pb)):.3f} m (<= 0 inside)")

# 1) Trajectories: 3D with flight-space prism and h_max, top view
fig = plt.figure(figsize=(14, 6), layout='constrained')
ax3 = fig.add_subplot(1, 2, 1, projection='3d')
ax2 = fig.add_subplot(1, 2, 2)
poly = v_poly[hull.vertices]                                             # counter-clockwise vertices
ring = np.vstack([poly, poly[:1]])
walls = [[(*poly[i], 0), (*poly[j], 0), (*poly[j], h_max), (*poly[i], h_max)]
         for i, j in zip(range(len(poly)), np.roll(np.arange(len(poly)), -1))]
ax3.add_collection3d(Poly3DCollection(walls, facecolor='0.5', alpha=0.08, edgecolor='0.6', lw=0.5))
ax3.plot(ring[:, 0], ring[:, 1], 0*ring[:, 0], color='0.5', lw=0.8, label='flight space')
ax3.plot(ring[:, 0], ring[:, 1], 0*ring[:, 0] + h_max, 'r', lw=1, label=f'h_max = {h_max} m')
ax2.fill(poly[:, 0], poly[:, 1], color='0.5', alpha=0.15, label='flight space')
for p, pk, name in ((p1, p1k, '1'), (p2, p2k, '2'), (pb, pbk, 'b')):
    ax3.plot(p[:, 0], p[:, 1], alt(p), color=col[name], label=f'p{name}')
    ax3.plot(pk[:, 0], pk[:, 1], alt(pk), 'o', ms=2, color=col[name])
    ax2.plot(p[:, 0], p[:, 1], color=col[name], label=f'p{name}')
    ax2.plot(pk[:, 0], pk[:, 1], 'o', ms=2, color=col[name])
for s, i, ls, when in ((s1, 0, '-', 'start'), (s1, -1, '--', 'catch'), (s2, -1, ':', 'end')):
    q = {key: sol(s['stage']).sample(s[key], grid='control')[1][i] * [1, 1, -1] for key in ('p1', 'p2', 'pb')}
    for key in ('p1', 'p2'):
        ax3.plot(*zip(q[key], q['pb']), color='k', ls=ls, lw=1.2,
                 label=f'cables at {when}' if key == 'p1' else None)
    ax3.scatter(*np.array([q['p1'], q['p2'], q['pb']]).T, color='k', s=12)   # drones and basket at that instant
ax3.plot(po[:, 0], po[:, 1], alt(po), 'k:', label='ball')
ax2.plot(po[:, 0], po[:, 1], 'k:', label='ball')
ax3.scatter(pb1[-1, 0], pb1[-1, 1], alt(pb1)[-1], color='r', s=30, label='catch')
ax2.plot(pb1[-1, 0], pb1[-1, 1], 'r*', ms=10, label='catch')
for pane in (ax3.xaxis.pane, ax3.yaxis.pane, ax3.zaxis.pane):
    pane.fill = False
ax3.set(xlabel='x [m]', ylabel='y [m]', zlabel='altitude [m]'); ax3.set_aspect('equal')
ax2.set(xlabel='x [m]', ylabel='y [m]', aspect='equal'); ax2.grid(True)
ax3.legend(fontsize=8, loc='upper left'); ax2.legend(fontsize=8)
fig.suptitle('Trajectories (dots: control grid)')

# 2) Positions (dots: control grid)
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout='constrained')
for j, (ylabel, f) in enumerate((('x [m]', lambda p: p[:, 0]), ('y [m]', lambda p: p[:, 1]),
                                 ('altitude [m]', alt))):
    for p, pk, name in ((p1, p1k, '1'), (p2, p2k, '2'), (pb, pbk, 'b')):
        axs[j].plot(t, f(p), color=col[name], label=f'p{name}')
        axs[j].plot(tk, f(pk), 'o', ms=3, color=col[name])
    axs[j].plot(to, f(po), 'k:', label='ball')
    axs[j].set_ylabel(ylabel)
decorate(fig, axs, 'Positions (dots: control grid)')

# 3) Velocities (NED)
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout='constrained')
for j, axis in enumerate('xyz'):
    for v, name in ((v1, '1'), (v2, '2'), (vb, 'b')):
        axs[j].plot(t, v[:, j], color=col[name], label=f'v{name}')
    axs[j].plot(to, vo[:, j], 'k:', label='ball')
    axs[j].set_ylabel(f'v{axis} [m/s]')
decorate(fig, axs, 'Velocities (NED; vb jumps at the catch: momentum of basket + ball)')

# 4) Controls: piecewise constant -> steps; the rate constraint acts on the jump at each switch
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout='constrained')
for u, name in ((u1, '1'), (u2, '2')):
    axs[0].step(tu, nrm(u), where='post', color=col[name], label=f'u{name}')
    axs[1].step(tu, np.rad2deg(np.arccos(-u[:, 2] / nrm(u))), where='post', color=col[name], label=f'u{name}')
for s in (s1, s2):
    for name, mk in (('1', 'o'), ('2', 's')):
        ts, us = sol(s['stage']).sample(s[f'u{name}'], grid='control')
        un, ts = nrm(us)[:-1], ts[:-1]                                   # |u_k| on [t_k, t_k+1), k = 0..N-1
        rate = np.diff(un) / np.diff(ts)                                 # (|u_k+1| - |u_k|) / dt, k = 0..N-2
        axs[2].vlines(ts[1:], 0, rate, color=col[name], lw=1)            # jump happens at switch t_k+1
        axs[2].plot(ts[1:], rate, mk, ms=4, mfc='none', color=col[name],
                    label=f'u{name}' if s is s1 else None)
axs[0].axhline(rho_min, color='r', lw=0.8, label='limits')
axs[0].axhline(rho_max, color='r', lw=0.8)
axs[1].axhline(np.rad2deg(theta_max), color='r', lw=0.8, label='limit')
axs[2].axhline(rhodot_min, color='r', lw=0.8, label='limits')
axs[2].axhline(rhodot_max, color='r', lw=0.8)
axs[2].axhline(0, color='k', lw=0.5)
axs[0].set_ylabel('|u| [N]'); axs[1].set_ylabel('thrust tilt [deg]')
axs[2].set_ylabel('(|u_k+1| - |u_k|) / dt [N/s]')
decorate(fig, axs, 'Thrust (rate: jump at each switch divided by the interval length)')

# 5) Cables: tension, tilt, stretch (line: interpolated, dots: points where constraints are enforced)
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout='constrained')
for i, (p, pc, name) in enumerate(((p1, p1c, '1'), (p2, p2c, '2'))):
    axs[0].plot(t, tau[:, i], color=col[name], lw=1, label=f'cable {name}')
    axs[0].plot(tc, tauc[:, i], '.', ms=3, color=col[name])
    axs[1].plot(t, tilt(p, pb), color=col[name], lw=1, label=f'cable {name}')
    axs[1].plot(tc, tilt(pc, pbc), '.', ms=3, color=col[name])
    axs[2].plot(t, stretch[i], color=col[name], label=f'cable {name}')
axs[0].axhline(tau_min, color='r', lw=0.8, label='tau_min')
axs[1].axhline(np.rad2deg(beta_max), color='r', lw=0.8, label='beta_max')
axs[2].axhline(0, color='k', lw=0.5)
axs[0].set_ylabel('tension [N]'); axs[1].set_ylabel('cable tilt [deg]'); axs[2].set_ylabel('stretch |l| - l0 [m]')
decorate(fig, axs, f'Cables (dots: {CNAME}, where tension and tilt are constrained)')

# 6) Catch: basket relative to ball (stage 1)
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout='constrained')
axs[0].plot(to, nrm(pb1 - po), label='|pb - po|')
axs[0].axhline(np.sqrt(eps_catch), color='r', lw=0.8, label='catch radius')
axs[1].plot(to, nrm(vb1 - vo), label='|vb - vo|')
axs[0].set_ylabel('distance [m]'); axs[1].set_ylabel('relative speed [m/s]')
decorate(fig, axs, 'Basket relative to ball (stage 1)')

# 7) Path constraints: altitude, drone separation, flight space
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout='constrained')
for p, name in ((p1, '1'), (p2, '2'), (pb, 'b')):
    axs[0].plot(t, alt(p), color=col[name], label=f'p{name}')
    axs[2].plot(t, margin(p), color=col[name], label=f'p{name}')
axs[0].axhline(0, color='r', lw=0.8, label='floor, h_min, h_max')
axs[0].axhline(h_min, color='r', lw=0.8)
axs[0].axhline(h_max, color='r', lw=0.8)
axs[1].plot(t, nrm(p1[:, :2] - p2[:, :2]), color='k', label='|p1 - p2| (xy)')
axs[1].axhline(d_min, color='r', lw=0.8, label='d_min')
axs[2].axhline(0, color='r', lw=0.8, label='boundary')
axs[0].set_ylabel('altitude [m]'); axs[1].set_ylabel('distance [m]')
axs[2].set_ylabel('max(A p - b) [m]')
decorate(fig, axs, 'Path constraints (flight-space margin <= 0 inside)')

plt.show()