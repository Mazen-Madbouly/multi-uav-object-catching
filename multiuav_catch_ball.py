import casadi as ca
import rockit as r
import numpy as np
import scipy.spatial as sp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

g = 9.81

# Parameters
m_d = 2.0          # drone mass (kg)
m_b = 0.2          # basket mass (kg)
m_o = 0.05         # ball mass (kg)

k  = 73.9499472    # cable spring coefficinet
c  = -1.41736458   # cable damping coefficient
l0 = 1.40522405    # cable natural length

# Hyperparameters
dt1guess = 1
dt2guess = 3
t1_guess = dt1guess
t2_guess = t1_guess + dt2guess
w_u = 1e-3         # weight on thrust magnitude in cost function
w_v = 10           # weight on relative velocity magnitude in cost function

# Simulation parameters
N1 = 60     # phase 1 sampled points
N2 = 30     # phase 2 sampled points

# Initial & terminal conditions
h0 = 0.5                   # initial altitude of basket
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
    stage.subject_to(tau1 >= tau_min)                                       # positive tension
    stage.subject_to(tau2 >= tau_min)                                       # positive tension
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
    stage.method(r.MultipleShooting(N=N, M=1, intg='rk'))
    # stage.method(r.DirectCollocation(N=N, M=1, degree=3, scheme='radau'))

    return dict(stage=stage, p1=p1, p2=p2, pb=pb, po=po, v1=v1, v2=v2, vb=vb,
                vo=vo, a1=a1, a2=a2, ab=ab, u1=u1, u2=u2, tau1=tau1, tau2=tau2)

def link_stages(ocp, s1, s2):
    '''Define the continuity constraints to end time and states of stage1 and the
    initial time and state of stage2 to link them together.
    '''
    stage1 = s1['stage']
    stage2 = s2['stage']
    ocp.subject_to(stage1.tf == stage2.t0)
    # TODO: Check whether its needed to add an explict constraint for mass jump between stages
    for i in range(len(stage2.states)):
        ocp.subject_to(stage2.at_t0(stage2.states[i]) == stage1.at_tf(stage1.states[i]))
    ocp.subject_to(stage2.at_t0(s2['vb']) == (m_b*stage1.at_tf(s1['vb']) + m_o*stage1.at_tf(s1['vo']) / (m_b+m_o)))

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
n = stage2.at_tf(ca.cross(s2['pb']-s2['p1'] , s2['pb']-s2['p2']))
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

try:
    sol = ocp.solve()
    print(f"T1 = {sol.value(stage1.T):.3f} s, T2 = {sol.value(stage2.T):.3f} s")
except Exception as e:
    print("Optimization failed:")
    print(e)
    raise
#except RuntimeError:
#    sol = ocp.non_converged_solution
#    ocp.show_infeasibilities(1e-6)  # constraints violated by more than 1e-6

stats = sol.stats
print(f"\n{stats['return_status']} after {stats['iter_count']} iterations")

if not stats['success']:
    print("*** Not converged: plots show the last iterate, not an optimum ***")

# Debugging
ocp.spy()

# =============================================================================
# Post-processing
# Sampling as in the rockit examples: sol(stage).sample(expr, grid=...)
#   'integrator' + refine : collocation polynomial inside each interval (curves)
#   'integrator_roots'    : collocation points, where grid='integrator_roots' constraints act
#   'control'             : control grid, N+1 points (the last one repeats the last control)
# =============================================================================
COLLOCATION = False   # False for MultipleShooting(intg='idas')
REFINE = 10 if COLLOCATION else None
CGRID  = 'integrator_roots' if COLLOCATION else 'control'   # where the path constraints are enforced

T1, T2 = sol.value(stage1.T), sol.value(stage2.T)

def sample(key, grid='integrator', stages=(s1, s2)):
    '''sol(stage).sample of s[key] on each stage, joined in time.'''
    kw = dict(refine=REFINE) if grid == 'integrator' and REFINE else {}
    ts, xs = zip(*[sol(s['stage']).sample(s[key], grid=grid, **kw) for s in stages])
    return np.concatenate(ts), np.concatenate(xs)

def decorate(fig, axs, title):
    '''Catch marker, grid and legend for a column of time plots.'''
    for ax in axs:
        ax.axvline(T1, color='k', ls='--', lw=0.8)                      # catch
        ax.grid(True)
        ax.legend(fontsize=8, loc='best')
    axs[-1].set_xlabel('t [s]')
    fig.suptitle(title)

def tension_from_states(s):
    '''Tensions [tau1; tau2] that satisfy the stage's algebraic equations for given states and
    thrust. The equations are linear in tau, so this is exact. At the collocation points it equals
    the solved tau1, tau2; in between it follows the state polynomial and the piecewise-constant
    thrust, instead of extrapolating the algebraic polynomial to the interval start.'''
    taus = ca.vertcat(s['tau1'], s['tau2'])
    G = ca.vertcat(ca.dot(s['pb'] - s['p1'], s['ab'] - s['a1']) + ca.sumsqr(s['vb'] - s['v1']),
                   ca.dot(s['pb'] - s['p2'], s['ab'] - s['a2']) + ca.sumsqr(s['vb'] - s['v2']))
    return -ca.solve(ca.jacobian(G, taus), ca.substitute(G, taus, ca.DM.zeros(2)))

for s in (s1, s2):
    s['tau'] = tension_from_states(s)

alt  = lambda p: -p[:, 2]                                                        # NED -> altitude
nrm  = lambda x: np.linalg.norm(x, axis=1)
tilt = lambda p, pb: np.rad2deg(np.arccos((pb[:, 2] - p[:, 2]) / nrm(pb - p)))   # cable from vertical
col  = {'1': 'C0', '2': 'C1', 'b': 'C2'}                                         # drone 1, drone 2, basket

# Sample
t,  p1  = sample('p1');                          _, p2  = sample('p2');   _, pb = sample('pb')
_,  v1  = sample('v1');                          _, v2  = sample('v2');   _, vb = sample('vb')
_,  tau = sample('tau');                         tau1, tau2 = tau[:, 0], tau[:, 1]
tk, p1k = sample('p1', grid='control');          _, p2k = sample('p2', grid='control')
_,  pbk = sample('pb', grid='control')
tr, p1r = sample('p1', grid=CGRID); _, p2r = sample('p2', grid=CGRID)
_,  pbr = sample('pb', grid=CGRID)
_,  tau1r = sample('tau1', grid=CGRID); _, tau2r = sample('tau2', grid=CGRID)
tu, u1  = sample('u1', grid='control');          _, u2  = sample('u2', grid='control')
to, po  = sample('po', stages=(s1,));            _, vo  = sample('vo', stages=(s1,))
_,  pb1 = sample('pb', stages=(s1,));            _, vb1 = sample('vb', stages=(s1,))

# Summary: catch = end of stage 1, constraint check on the plotted samples
print(f"T1 = {T1:.3f} s, T2 = {T2:.3f} s")
print(f"catch: |pb-po| = {nrm(pb1 - po)[-1]:.3f} m (max {np.sqrt(eps_catch):.3f}), "
      f"|vb-vo| = {nrm(vb1 - vo)[-1]:.3f} m/s, basket altitude = {alt(pb1)[-1]:.2f} m")
margin = lambda p: np.max(p[:, :2] @ A.T - b, axis=1)                  # flight space: <= 0 inside
print(f"min tension: {min(tau1r.min(), tau2r.min()):.3f} N at collocation points, "
      f"{min(tau1.min(), tau2.min()):.3f} N along the trajectory (min {tau_min})")
print(f"max cable tilt: {max(tilt(p1, pb).max(), tilt(p2, pb).max()):.2f} deg (max {np.rad2deg(beta_max):.0f})")
print(f"min basket altitude: {alt(pb).min():.3f} m, max |length - L|: "
      f"{max(np.abs(nrm(pb - p1) - L).max(), np.abs(nrm(pb - p2) - L).max()):.4f} m")
print(f"max flight-space margin: {max(margin(p).max() for p in (p1, p2, pb)):.3f} m (<= 0 inside)")

# 1) Trajectories: 3D with flight-space prism and h_max, top view
fig = plt.figure(figsize=(14, 6), layout='constrained')
ax3 = fig.add_subplot(1, 2, 1, projection='3d')
ax2 = fig.add_subplot(1, 2, 2)
poly = v_poly[hull.vertices]                                            # counter-clockwise vertices
ring = np.vstack([poly, poly[:1]])
walls = [[(*poly[i], 0), (*poly[j], 0), (*poly[j], h_max), (*poly[i], h_max)]
         for i, j in zip(range(len(poly)), np.roll(np.arange(len(poly)), -1))]
ax3.add_collection3d(Poly3DCollection(walls, facecolor='0.5', alpha=0.08, edgecolor='0.6', lw=0.5))
ax3.plot(ring[:, 0], ring[:, 1], 0*ring[:, 0], color='0.5', lw=0.8, label='flight space')
ax3.plot(ring[:, 0], ring[:, 1], 0*ring[:, 0] + h_max, 'r', lw=1, label=f'h_max = {h_max} m')
ax2.fill(poly[:, 0], poly[:, 1], color='0.5', alpha=0.15, label='flight space')
for p, pk, k in ((p1, p1k, '1'), (p2, p2k, '2'), (pb, pbk, 'b')):
    ax3.plot(p[:, 0], p[:, 1], alt(p), color=col[k], label=f'p{k}')
    ax3.plot(pk[:, 0], pk[:, 1], alt(pk), 'o', ms=2, color=col[k])
    ax2.plot(p[:, 0], p[:, 1], color=col[k], label=f'p{k}')
    ax2.plot(pk[:, 0], pk[:, 1], 'o', ms=2, color=col[k])
for s, i, ls, name in ((s1, 0, '-', 'start'), (s1, -1, '--', 'catch'), (s2, -1, ':', 'end')):
    q = {key: sol(s['stage']).sample(s[key], grid='control')[1][i] * [1, 1, -1] for key in ('p1', 'p2', 'pb')}
    for key in ('p1', 'p2'):
        ax3.plot(*zip(q[key], q['pb']), color='k', ls=ls, lw=1.2,
                 label=f'cables at {name}' if key == 'p1' else None)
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
fig.suptitle('Trajectories (control grid)')

# 2) Positions (dots: control grid)
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout='constrained')
for j, (ylabel, f) in enumerate((('x [m]', lambda p: p[:, 0]), ('y [m]', lambda p: p[:, 1]),
                                 ('altitude [m]', alt))):
    for p, pk, k in ((p1, p1k, '1'), (p2, p2k, '2'), (pb, pbk, 'b')):
        axs[j].plot(t, f(p), color=col[k], label=f'p{k}')
        axs[j].plot(tk, f(pk), 'o', ms=3, color=col[k])
    axs[j].plot(to, f(po), 'k:', label='ball')
    axs[j].set_ylabel(ylabel)
decorate(fig, axs, 'Positions')

# 3) Velocities (NED)
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout='constrained')
for j, c in enumerate('xyz'):
    for v, k in ((v1, '1'), (v2, '2'), (vb, 'b')):
        axs[j].plot(t, v[:, j], color=col[k], label=f'v{k}')
    axs[j].plot(to, vo[:, j], 'k:', label='ball')
    axs[j].set_ylabel(f'v{c} [m/s]')
decorate(fig, axs, 'Velocities (NED)')

# 4) Controls: piecewise constant -> steps; rate constraint acts on the jump at each switch
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout='constrained')
for u, k in ((u1, '1'), (u2, '2')):
    axs[0].step(tu, nrm(u), where='post', color=col[k], label=f'u{k}')
    axs[1].step(tu, np.rad2deg(np.arccos(-u[:, 2] / nrm(u))), where='post', color=col[k], label=f'u{k}')
for s in (s1, s2):
    for k, mk in (('1', 'o'), ('2', 's')):
        ts, us = sol(s['stage']).sample(s[f'u{k}'], grid='control')
        un, ts = nrm(us)[:-1], ts[:-1]                                  # |u_k| on [t_k, t_k+1), k = 0..N-1
        rate = np.diff(un) / np.diff(ts)                                # (|u_k+1| - |u_k|) / dt, k = 0..N-2
        axs[2].vlines(ts[1:], 0, rate, color=col[k], lw=1)              # jump happens at switch t_k+1
        axs[2].plot(ts[1:], rate, mk, ms=4, mfc='none', color=col[k], label=f'u{k}' if s is s1 else None)
for y in (rho_min, rho_max):       axs[0].axhline(y, color='r', lw=0.8)
axs[1].axhline(np.rad2deg(theta_max), color='r', lw=0.8)
for y in (rhodot_min, rhodot_max): axs[2].axhline(y, color='r', lw=0.8)
axs[2].axhline(0, color='k', lw=0.5)
axs[0].set_ylabel('||u|| [N]'); axs[1].set_ylabel('thrust tilt [deg]')
axs[2].set_ylabel('(|u_k+1| - |u_k|) / dt [N/s]')
decorate(fig, axs, 'Controls (rate: jump at each switch, divided by the interval length)')

# 5) Cables (line: from states and thrust, dots: collocation points where constrained)
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout='constrained')
for p, pr, tz, tzr, k in ((p1, p1r, tau1, tau1r, '1'), (p2, p2r, tau2, tau2r, '2')):
    axs[0].plot(t, tz, color=col[k], lw=1, label=f'cable {k}')
    axs[0].plot(tr, tzr, '.', ms=3, color=col[k])
    axs[1].plot(t, tilt(p, pb), color=col[k], lw=1, label=f'cable {k}')
    axs[1].plot(tr, tilt(pr, pbr), '.', ms=3, color=col[k])
    axs[2].plot(t, nrm(pb - p) - L, color=col[k], label=f'cable {k}')
axs[0].axhline(tau_min, color='r', lw=0.8)
axs[1].axhline(np.rad2deg(beta_max), color='r', lw=0.8)
axs[0].set_ylabel('tension [N]'); axs[1].set_ylabel('cable tilt [deg]'); axs[2].set_ylabel('length - L [m]')
decorate(fig, axs, 'Cables (dots: collocation points, where tension and tilt are constrained)')

# 6) Catch: basket relative to ball (stage 1)
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout='constrained')
axs[0].plot(to, nrm(pb1 - po), label='|pb - po|')
axs[0].axhline(np.sqrt(eps_catch), color='r', lw=0.8, label='catch radius')
axs[1].plot(to, nrm(vb1 - vo), label='|vb - vo|')
axs[0].set_ylabel('distance [m]'); axs[1].set_ylabel('relative speed [m/s]')
decorate(fig, axs, 'Basket relative to ball')

# 7) Path constraints: altitude, drone separation, flight space
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), layout='constrained')
for p, k in ((p1, '1'), (p2, '2'), (pb, 'b')):
    axs[0].plot(t, alt(p), color=col[k], label=f'p{k}')
    axs[2].plot(t, margin(p), color=col[k], label=f'p{k}')
for y in (0, h_min, h_max): axs[0].axhline(y, color='r', lw=0.8)
axs[1].plot(t, nrm(p1[:, :2] - p2[:, :2]), color='k', label='|p1 - p2| (xy)')
axs[1].axhline(d_min, color='r', lw=0.8)
axs[2].axhline(0, color='r', lw=0.8)
axs[0].set_ylabel('altitude [m]'); axs[1].set_ylabel('distance [m]')
axs[2].set_ylabel('max(A p - b) [m]')
decorate(fig, axs, 'Path constraints (flight space: margin <= 0 inside)')

plt.show()