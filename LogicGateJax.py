import jax
import jax.numpy as jnp
from jax import jit, vmap, grad
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm
import shutil
from functools import partial
from typing import NamedTuple, Tuple
import numpy as np

# Enable 64-bit precision for better numerical stability
jax.config.update("jax_enable_x64", True)

# --------------------------------------------------
# State and parameter structures
# --------------------------------------------------
class LatticeState(NamedTuple):
    pos: jnp.ndarray    # (n, n, 2) - positions
    theta: jnp.ndarray  # (n, n) - rotations
    vel: jnp.ndarray    # (n, n, 2) - velocities
    omega: jnp.ndarray  # (n, n) - angular velocities
    time: float

class PhysicsParams(NamedTuple):
    d: float = 1.0
    m: float = 1.0
    I: float = 1.0
    k_t: float = 21000.0
    k_b: float = 100.0
    k_s: float = 2000.0
    k_c: float = 40.0
    k_a: float = 0.0
    beta_b: float = 1.0
    beta_s: float = 1.0
    gamma_x: float = 1.0
    gamma_theta: float = 1.0

class SimParams(NamedTuple):
    n: int = 11
    spacing: float = 1.0
    dt: float = 2e-3
    THETA0_1: float = 0.5
    omega_input1: float = 15.0
    R1: Tuple[int, int] = (2, 5)
    THETA0_2: float = 0.5
    omega_input2: float = 15.0
    R2: Tuple[int, int] = (8, 5)

# --------------------------------------------------
# Initialize parameters and state
# --------------------------------------------------
def create_k0_field(n: int, baseline: float = -1000.0, 
                   dip_amp: float = 8000.0, dip_sigma: float = 1) -> jnp.ndarray:
    """Create k0 field with Gaussian dips - this will be optimized later"""
    i_idx = jnp.arange(n)[:, None]
    j_idx = jnp.arange(n)[None, :]
    
    k0 = baseline * jnp.ones((n, n))
    # Single Gaussian dip at center
    i0, j0 = n/2, n/2
    k0 += dip_amp * jnp.exp(-((i_idx - i0)**2 + (j_idx - j0)**2) / (2 * dip_sigma**2))
    
    return k0

def init_state(sim_params: SimParams) -> LatticeState:
    """Initialize the lattice state"""
    n, spacing = sim_params.n, sim_params.spacing
    
    # Create position grid
    i_grid, j_grid = jnp.meshgrid(jnp.arange(n), jnp.arange(n), indexing='ij')
    pos = jnp.stack([i_grid * spacing, j_grid * spacing], axis=-1)
    
    return LatticeState(
        pos=pos,
        theta=jnp.zeros((n, n)),
        vel=jnp.zeros((n, n, 2)),
        omega=jnp.zeros((n, n)),
        time=0.0
    )

# --------------------------------------------------
# JAX-compatible utility functions
# --------------------------------------------------
@jit
def rotation_matrix(theta: float) -> jnp.ndarray:
    """Create 2D rotation matrix"""
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([[c, -s], [s, c]])

@jit
def cross2d(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """2D cross product"""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

@jit
def get_neighbours(a: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Get neighbor arrays with proper boundary conditions"""
    L = jnp.roll(a, 1, axis=0)
    R = jnp.roll(a, -1, axis=0)
    D = jnp.roll(a, 1, axis=1)
    U = jnp.roll(a, -1, axis=1)
    
    # Apply boundary conditions
    L = L.at[0].set(a[0])
    R = R.at[-1].set(a[-1])
    D = D.at[:, 0].set(a[:, 0])
    U = U.at[:, -1].set(a[:, -1])
    
    return L, R, D, U

# --------------------------------------------------
# Force computation (core physics)
# --------------------------------------------------
@jit
def compute_corner_positions(pos: jnp.ndarray, theta: jnp.ndarray, h: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute corner positions for all lattice elements"""
    n = pos.shape[0]
    local = jnp.array([[h, 0], [0, h], [-h, 0], [0, -h]])  # Shape: (4, 2)
    
    # Compute cos and sin for all theta values
    cos_theta = jnp.cos(theta)  # Shape: (n, n)
    sin_theta = jnp.sin(theta)  # Shape: (n, n)
    
    # Apply rotation to local coordinates
    # For each local point [x, y], rotated point is [x*cos - y*sin, x*sin + y*cos]
    local_x = local[:, 0]  # Shape: (4,)
    local_y = local[:, 1]  # Shape: (4,)
    
    # Broadcast and compute rotated coordinates
    # cos_theta and sin_theta are (n, n), local_x and local_y are (4,)
    # Result should be (n, n, 4, 2)
    rotated_x = local_x[None, None, :] * cos_theta[:, :, None] - local_y[None, None, :] * sin_theta[:, :, None]
    rotated_y = local_x[None, None, :] * sin_theta[:, :, None] + local_y[None, None, :] * cos_theta[:, :, None]
    
    # Stack to get d_vec with shape (n, n, 4, 2)
    d_vec = jnp.stack([rotated_x, rotated_y], axis=-1)
    
    # Add to positions
    corner = pos[:, :, None, :] + d_vec
    
    return corner, d_vec

@jit
def compute_forces(state: LatticeState, physics_params: PhysicsParams, k0: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute forces and torques on all lattice elements"""
    pos, theta, vel, omega = state.pos, state.theta, state.vel, state.omega
    n = pos.shape[0]
    h = physics_params.d / 2
    
    F = jnp.zeros_like(pos)
    Tau = jnp.zeros_like(theta)
    
    # Get corner positions
    corner, d_vec = compute_corner_positions(pos, theta, h)
    
    # Horizontal hinge springs
    def horizontal_hinge_force(i):
        # Connection between corners: corner[i, j, 0] - corner[i+1, j, 2]
        l = corner[i, :, 0] - corner[i+1, :, 2]  # Shape: (n, 2)
        Fh = -physics_params.k_t * l
        
        # Forces on elements
        F_i = Fh
        F_i_plus_1 = -Fh
        
        # Torques
        Tau_i = cross2d(d_vec[i, :, 0], Fh)
        Tau_i_plus_1 = cross2d(d_vec[i+1, :, 2], -Fh)
        
        return F_i, F_i_plus_1, Tau_i, Tau_i_plus_1
    
    # Apply horizontal hinges
    for i in range(n-1):
        F_i, F_i_plus_1, Tau_i, Tau_i_plus_1 = horizontal_hinge_force(i)
        F = F.at[i].add(F_i)
        F = F.at[i+1].add(F_i_plus_1)
        Tau = Tau.at[i].add(Tau_i)
        Tau = Tau.at[i+1].add(Tau_i_plus_1)
    
    # Vertical hinge springs
    def vertical_hinge_force(j):
        # Connection between corners: corner[i, j, 1] - corner[i, j+1, 3]
        l = corner[:, j, 1] - corner[:, j+1, 3]  # Shape: (n, 2)
        Fv = -physics_params.k_t * l
        
        # Forces on elements
        F_j = Fv
        F_j_plus_1 = -Fv
        
        # Torques
        Tau_j = cross2d(d_vec[:, j, 1], Fv)
        Tau_j_plus_1 = cross2d(d_vec[:, j+1, 3], -Fv)
        
        return F_j, F_j_plus_1, Tau_j, Tau_j_plus_1
    
    # Apply vertical hinges
    for j in range(n-1):
        F_j, F_j_plus_1, Tau_j, Tau_j_plus_1 = vertical_hinge_force(j)
        F = F.at[:, j].add(F_j)
        F = F.at[:, j+1].add(F_j_plus_1)
        Tau = Tau.at[:, j].add(Tau_j)
        Tau = Tau.at[:, j+1].add(Tau_j_plus_1)
    
    # Damping
    F -= physics_params.gamma_x * vel
    
    # Rotational springs and damping
    L, R, D, U = get_neighbours(theta)
    lW, rW, dW, uW = get_neighbours(omega)
    
    Tau += (-physics_params.k_b * ((2*theta) - (R + L))
            -physics_params.k_b * ((2*theta) - (U + D))
            -physics_params.k_s * ((2*theta) + (R + L))
            -physics_params.k_s * ((2*theta) + (U + D))
            -physics_params.k_c * ((theta-R)**3 + (theta-L)**3 + (theta-U)**3 + (theta-D)**3)
            -physics_params.gamma_theta * omega
            -physics_params.beta_b * ((2*omega) - (rW + lW))
            -physics_params.beta_b * ((2*omega) - (uW + dW))
            -physics_params.beta_s * ((2*omega) + (rW + lW))
            -physics_params.beta_s * ((2*omega) + (uW + dW))
            +physics_params.k_a * (R - L)
            +k0 * theta)
    
    return F, Tau

# --------------------------------------------------
# Time stepping
# --------------------------------------------------
@jit
def apply_boundary_conditions(state: LatticeState, sim_params: SimParams) -> LatticeState:
    """Apply boundary conditions (clamped edges) and driving conditions"""
    pos, theta, vel, omega, time = state.pos, state.theta, state.vel, state.omega, state.time
    n, spacing = sim_params.n, sim_params.spacing
    
    # Clamp all edges
    # Top and bottom edges
    vel = vel.at[:, 0, :].set(0)
    vel = vel.at[:, -1, :].set(0)
    omega = omega.at[:, 0].set(0)
    omega = omega.at[:, -1].set(0)
    theta = theta.at[:, 0].set(0)
    theta = theta.at[:, -1].set(0)
    pos = pos.at[:, 0, 1].set(0)
    pos = pos.at[:, -1, 1].set(spacing * (n - 1))
    
    # Left and right edges
    vel = vel.at[0, :, :].set(0)
    vel = vel.at[-1, :, :].set(0)
    omega = omega.at[0, :].set(0)
    omega = omega.at[-1, :].set(0)
    theta = theta.at[0, :].set(0)
    theta = theta.at[-1, :].set(0)
    pos = pos.at[0, :, 0].set(0)
    pos = pos.at[-1, :, 0].set(spacing * (n - 1))
    
    # Apply sinusoidal drives
    i1, j1 = sim_params.R1
    theta_1 = sim_params.THETA0_1 * jnp.sin(sim_params.omega_input1 * time)
    omega_1 = sim_params.THETA0_1 * sim_params.omega_input1 * jnp.cos(sim_params.omega_input1 * time)
    theta = theta.at[i1, j1].set(theta_1)
    omega = omega.at[i1, j1].set(omega_1)
    
    i2, j2 = sim_params.R2
    theta_2 = sim_params.THETA0_2 * jnp.sin(sim_params.omega_input2 * time)
    omega_2 = sim_params.THETA0_2 * sim_params.omega_input2 * jnp.cos(sim_params.omega_input2 * time)
    theta = theta.at[i2, j2].set(theta_2)
    omega = omega.at[i2, j2].set(omega_2)
    
    return LatticeState(pos=pos, theta=theta, vel=vel, omega=omega, time=time)

@jit
def step_forward(state: LatticeState, physics_params: PhysicsParams, 
                sim_params: SimParams, k0: jnp.ndarray) -> LatticeState:
    """Single time step of the simulation"""
    # Compute forces
    F, Tau = compute_forces(state, physics_params, k0)
    
    # Update velocities
    new_vel = state.vel + F / physics_params.m * sim_params.dt
    new_omega = state.omega + Tau / physics_params.I * sim_params.dt
    
    # Update positions
    new_pos = state.pos + new_vel * sim_params.dt
    new_theta = state.theta + new_omega * sim_params.dt
    new_time = state.time + sim_params.dt
    
    new_state = LatticeState(pos=new_pos, theta=new_theta, vel=new_vel, 
                            omega=new_omega, time=new_time)
    
    # Apply boundary conditions
    return apply_boundary_conditions(new_state, sim_params)

# --------------------------------------------------
# Simulation runner
# --------------------------------------------------
@jit
def simulate_steps(initial_state: LatticeState, physics_params: PhysicsParams,
                  sim_params: SimParams, k0: jnp.ndarray, n_steps: int) -> LatticeState:
    """Run multiple simulation steps"""
    def step_fn(state, _):
        new_state = step_forward(state, physics_params, sim_params, k0)
        return new_state, new_state
    
    final_state, states = jax.lax.scan(step_fn, initial_state, None, length=n_steps)
    return states

# --------------------------------------------------
# Visualization helpers (non-JAX)
# --------------------------------------------------
def cyclic_color(a): 
    return cm.hsv(((5*a) % (2*np.pi)) / (2*np.pi))

def hinge_color(val): 
    return cm.coolwarm((val + 20) / 40)

# --------------------------------------------------
# Main simulation and visualization
# --------------------------------------------------
def run_simulation():
    # Initialize parameters
    physics_params = PhysicsParams()
    sim_params = SimParams()
    
    # Create k0 field
    k0 = create_k0_field(sim_params.n)
    
    # Initialize state
    initial_state = init_state(sim_params)
    
    # Create stagger pattern for visualization
    i_idx = np.arange(sim_params.n)[:, None]
    j_idx = np.arange(sim_params.n)[None, :]
    stagger = (-1.)**(i_idx + j_idx)
    
    # Simulation setup
    n_frames = int(0.5 / sim_params.dt)
    h = physics_params.d / 2
    local = np.array([[h, 0], [0, h], [-h, 0], [0, -h]])
    
    # Animation setup
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal')
    ax.set_xlim(-1, sim_params.spacing * (sim_params.n - 1) + 1)
    ax.set_ylim(-1, sim_params.spacing * (sim_params.n - 1) + 1)
    ax.set_title(f'JAX Dual θ-drives at R1={sim_params.R1} and R2={sim_params.R2}')
    
    # Create patches and hinge lines
    patches = [plt.Polygon(np.zeros((4, 2)), ec='black', lw=0.3) 
               for _ in range(sim_params.n * sim_params.n)]
    for pg in patches:
        ax.add_patch(pg)
    
    hinge_lines, hinge_cols = [], []
    k0_np = np.array(k0)  # Convert to numpy for visualization
    
    # Horizontal hinges
    for i in range(sim_params.n - 1):
        for j in range(sim_params.n):
            hinge_lines.append(ax.plot([], [], lw=2)[0])
            hinge_cols.append(hinge_color(0.5 * (k0_np[i, j] + k0_np[i+1, j])))
    
    # Vertical hinges
    for i in range(sim_params.n):
        for j in range(sim_params.n - 1):
            hinge_lines.append(ax.plot([], [], lw=2)[0])
            hinge_cols.append(hinge_color(0.5 * (k0_np[i, j] + k0_np[i, j+1])))
    
    for ln, c in zip(hinge_lines, hinge_cols):
        ln.set_color(c)
    
    # Current simulation state
    current_state = initial_state
    
    def animate(frame):
        nonlocal current_state
        
        # Step forward
        current_state = step_forward(current_state, physics_params, sim_params, k0)
        
        # Convert JAX arrays to numpy for visualization
        pos_np = np.array(current_state.pos)
        theta_np = np.array(current_state.theta)
        
        # Update patches
        k = 0
        for i in range(sim_params.n):
            for j in range(sim_params.n):
                c, s = np.cos(theta_np[i, j]), np.sin(theta_np[i, j])
                Rm = np.array([[c, -s], [s, c]])
                verts = pos_np[i, j] + local @ Rm.T
                patches[k].set_xy(verts)
                patches[k].set_facecolor(cyclic_color(stagger[i, j] * theta_np[i, j]))
                k += 1
        
        # Update hinge lines
        idx = 0
        # Horizontal hinges
        for i in range(sim_params.n - 1):
            for j in range(sim_params.n):
                CR = patches[i * sim_params.n + j].get_xy()[0]
                CL = patches[(i + 1) * sim_params.n + j].get_xy()[2]
                hinge_lines[idx].set_data([CR[0], CL[0]], [CR[1], CL[1]])
                idx += 1
        
        # Vertical hinges
        for i in range(sim_params.n):
            for j in range(sim_params.n - 1):
                CU = patches[i * sim_params.n + j].get_xy()[1]
                CD = patches[i * sim_params.n + (j + 1)].get_xy()[3]
                hinge_lines[idx].set_data([CU[0], CD[0]], [CU[1], CD[1]])
                idx += 1
        
        return patches + hinge_lines
    
    # Create and run animation
    ani = animation.FuncAnimation(fig, animate, frames=n_frames, 
                                 interval=500 * sim_params.dt, blit=True)
    plt.show()
    
    return ani

# --------------------------------------------------
# Target function for optimization (example)
# --------------------------------------------------
@jit
def compute_target_metric(states: LatticeState, target_pattern: jnp.ndarray) -> float:
    """Example target function - minimize difference from target theta pattern"""
    final_theta = states.theta[-1]  # Last time step
    return jnp.sum((final_theta - target_pattern)**2)

# Gradient of target with respect to k0
target_grad = jit(grad(lambda k0, states, target: compute_target_metric(states, target), argnums=0))

if __name__ == "__main__":
    run_simulation()