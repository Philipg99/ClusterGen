import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def plot_multidim_interactive(data, y=None, title= None):
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    if y is None:
        clusters = np.zeros(data.shape[0], dtype=int)
    else:
        clusters = np.asarray(y)

    if title is None:
        title = "Interactive Multi-Dimensional Scatter Plot"

    n_samples, n_features = data.shape
    unique_clusters = np.unique(clusters)
    cmap = plt.colormaps['viridis'].resampled(len(unique_clusters))
    
    # Determine maximum available dimensions up front (caps at 3)
    plot_dims = min(3, n_features)
    
    state = {
        'dims': [i for i in range(plot_dims)] + [0] * (3 - plot_dims),
        'current_proj_3d': (plot_dims == 3)
    }

    fig = plt.figure(figsize=(12, 8))
    
    # Redefined plotting area: Expanded to use the left/center, saving the right for vertical sliders
    plot_rect = [0.05, 0.1, 0.75, 0.8]
    
    # Initialize the correct initial axes projection layout structures
    if state['current_proj_3d']:
        ax = fig.add_axes(plot_rect, projection='3d')
    else:
        ax = fig.add_axes(plot_rect)

    def draw_plot():
        nonlocal ax
        
        is_3d = (plot_dims == 3)
        chosen_features = state['dims'][:plot_dims]
        
        # Dynamic Safe Swap without wrecking layout structures
        if is_3d != state['current_proj_3d']:
            ax.remove()  # Clean up memory allocation footprint completely
            if is_3d:
                ax = fig.add_axes(plot_rect, projection='3d')
            else:
                ax = fig.add_axes(plot_rect)
            state['current_proj_3d'] = is_3d
        else:
            ax.clear()

        # Optimization: Slice data columns once outside the loop
        active_data = data[:, chosen_features]

        # Fast Plot execution rendering paths 
        for i, c in enumerate(unique_clusters):
            mask = (clusters == c)
            c_points = active_data[mask]
            color = cmap(i)
            
            # NOTE: alpha=0.6 adds transparency, linewidths=0 removes the outlines
            if plot_dims == 1:
                ax.scatter(c_points[:, 0], np.zeros_like(c_points[:, 0]), 
                           color=color, s=50, alpha=0.6, linewidths=0)
            elif plot_dims == 2:
                ax.scatter(c_points[:, 0], c_points[:, 1], 
                           color=color, s=50, alpha=0.6, linewidths=0, zorder=5)
            else:  # 3D
                ax.scatter(c_points[:, 0], c_points[:, 1], c_points[:, 2], 
                           color=color, s=40, alpha=0.6, linewidths=0)

        # Labels mapping assignment handling 
        ax.set_xlabel(f"Dim {state['dims'][0]}")
        if plot_dims > 1: 
            ax.set_ylabel(f"Dim {state['dims'][1]}")
        if plot_dims > 2: 
            ax.set_zlabel(f"Dim {state['dims'][2]}")
            
        ax.set_title(title, pad=20)
        
        # Guard scatter margin padding bounds
        if plot_dims < 3:
            ax.relim()
            ax.autoscale_view()
            
        fig.canvas.draw_idle()

    # --- UI Callbacks ---
    def make_callback(axis_idx):
        return lambda val: update_dim(axis_idx, val)

    def update_dim(axis_idx, val):
        state['dims'][axis_idx] = int(val)
        draw_plot()

    # --- UI Component Generation Assembly ---
    ui = {}
    
    slider_titles = ['X Axis', 'Y Axis', 'Z Axis']
    
    # Calculate right vertical slider positions (left, bottom, width, height)
    slider_rects = [
        [0.85, 0.15, 0.02, 0.7],  # X Slider
        [0.90, 0.15, 0.02, 0.7],  # Y Slider
        [0.95, 0.15, 0.02, 0.7]   # Z Slider
    ]

    for d in range(plot_dims):
        ax_slider = fig.add_axes(slider_rects[d], facecolor='#f4f4f4')
        
        # Slider configured to only land on whole integers, set to vertical
        slider = Slider(
            ax=ax_slider,
            label=slider_titles[d],
            valmin=0,
            valmax=n_features - 1,
            valinit=state['dims'][d],
            valfmt='%0.0f',       # Show numbers as integers
            valstep=1,            # Crucial: forces discrete integer steps
            orientation='vertical' # Set orientation to vertical
        )
        slider.on_changed(make_callback(d))
        
        ui[f'slider_{d}'] = slider

    draw_plot()
    return fig, ui

def plot_heatmap(mat, title="Distance Matrix Heatmap"):
    plt.figure(figsize=(8, 8))
    plt.imshow(mat, cmap="viridis")
    plt.title(title)
    plt.colorbar(label="Value")
    plt.xlabel("Point Index")
    plt.ylabel("Point Index")
    plt.tight_layout()
    plt.show()