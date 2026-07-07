import numpy as np
from scipy.linalg import block_diag
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.cluster.hierarchy import linkage
from scipy.stats import norm
from scipy.special import erf

def dc_dist_from_dist_mat(mat):
    mst = minimum_spanning_tree(mat)
    return mst.max()


def add_2d_skew_gaussian(matrix, points, scale=1.5, amplitude=10.0, skew_range=(-2.0, 2.0), sigma_cutoff=3.0):
    """
    Modifies a non-square matrix in place by adding a 2D Skew-Normal distribution centered at each point.
    
    Parameters:
    - matrix: 2D numpy array (num_rows x num_cols) to modify.
    - points: Array of shape (num_points, 2) containing coordinates [[r1, c1], [r2, c2]...].
    - scale: Standard deviation (width) of the Gaussian.
    - amplitude: Peak multiplier height of the added values.
    - skew_range: Tuple of (min_skew, max_skew) for alpha parameters.
    - sigma_cutoff: How many standard deviations to compute before truncating (4.0 is >99.9% of mass).
    """
    num_rows, num_cols = matrix.shape
    num_points = len(points)
    
    # 1. Pre-generate random alphas outside the loop for speed
    alphas_r = np.random.uniform(skew_range[0], skew_range[1], num_points)
    alphas_c = np.random.uniform(skew_range[0], skew_range[1], num_points)
    
    # 2. Pre-calculate constants to favor multiplication over division inside the loop
    inv_scale = 1.0 / scale
    norm_factor = 1.0 / (2 * np.pi * scale**2)
    sqrt2 = np.sqrt(2)
    
    # Calculate bounding box radius based on standard deviations
    radius = int(np.ceil(scale * sigma_cutoff))
    
    for i, (r0, c0) in enumerate(points):
        # 3. Determine local bounding box bounds
        r_min = max(0, int(r0) - radius)
        r_max = min(num_rows, int(r0) + radius + 1)
        c_min = max(0, int(c0) - radius)
        c_max = min(num_cols, int(c0) + radius + 1)
        
        # Skip if the bounding box is completely outside the matrix
        if r_min >= r_max or c_min >= c_max:
            continue
            
        # 4. Create lightweight local grid slices (utilizing NumPy broadcasting)
        r_slice = np.arange(r_min, r_max)[:, None]
        c_slice = np.arange(c_min, c_max)[None, :]
        
        # 5. Compute local distances (preserves sub-pixel float accuracy of r0, c0)
        dr = (r_slice - r0) * inv_scale
        dc = (c_slice - c0) * inv_scale
        
        # 6. Compute Base 2D Gaussian (phi_2d)
        phi_2d = np.exp(-0.5 * (dr**2 + dc**2)) * norm_factor
        
        # 7. Compute Skew Factor using erf (Fast equivalent to 2 * norm.cdf)
        skew_argument = alphas_r[i] * dr + alphas_c[i] * dc
        skew_factor = 1.0 + erf(skew_argument / sqrt2)
        
        # 8. Combine, normalize locally, and add in-place
        skew_gaussian_pdf = phi_2d * skew_factor
        local_max = skew_gaussian_pdf.max()
        
        if local_max > 0:
            matrix[r_min:r_max, c_min:c_max] += (skew_gaussian_pdf / local_max) * amplitude
            
    return matrix


def sample_matrix_points(shape, num_points, upper_only=False):

    num_rows, num_cols = shape
    
    # 1. Uniformly sample random row and column indices across the full shape
    rows = np.random.randint(0, num_rows, size=num_points)
    cols = np.random.randint(0, num_cols, size=num_points)
    
    # 2. If flagged, flip the lower triangle points over the virtual diagonal
    if upper_only:
            
        lower_mask = rows > cols
        rows[lower_mask], cols[lower_mask] = cols[lower_mask], rows[lower_mask]
    
    # 3. Stack into a list of coordinate pairs
    return np.vstack((rows, cols)).T



def make_cluster(cluster_size, 
                 relative_density = 1, 
                 warp_count_modifier = 1, 
                 warp_mean_modifier= 1, 
                 warp_std_modifier = 1, 
                 warp_skew_modifier = 1,
                 include_sub_warps = True,
                 sub_warp_modifier = 3, 
                 rescale_zero = 10,
                 include_null_waps = False,
                 null_warp_count_modifier = 1, 
                 debug=False):

    warpings = int((cluster_size**0.5)*warp_count_modifier)
    warp_mean = (cluster_size**0.5)*warp_mean_modifier
    warp_std = (cluster_size**0.5)*warp_std_modifier
    skew_range = (-warp_skew_modifier,warp_skew_modifier)

    if include_sub_warps:
        sub_warpings = int(warpings**2)
        sub_warp_mean = warp_mean*0.5
        sub_warp_std = warp_std*0.5
        

    if debug:
            print(locals().items())

    
    mat = np.zeros((cluster_size, cluster_size)) + 1

    warping_points = sample_matrix_points(shape = mat.shape, num_points = warpings, upper_only=True)
    mat = add_2d_skew_gaussian(mat, 
                               warping_points, 
                               scale=warp_std, 
                               amplitude=warp_mean, 
                               skew_range=skew_range)
    if include_sub_warps:
        sub_warping_points = sample_matrix_points(shape = mat.shape, num_points = sub_warpings, upper_only=True)
        mat = add_2d_skew_gaussian(mat, 
                   sub_warping_points, 
                   scale=sub_warp_std, 
                   amplitude=sub_warp_mean, 
                   skew_range=skew_range)

        
        
    upper_tri = np.triu(mat, k=1)
    mat = upper_tri + upper_tri.T

    if rescale_zero:
        mat = np.maximum(0, mat - np.percentile(mat,rescale_zero))

    return mat, dc_dist_from_dist_mat(mat)



def make_intercluster(shape, 
                      dc_dist,  
                      warp_count_modifier = 1, 
                      warp_mean_modifier= 1, 
                      warp_std_modifier = 1, 
                      warp_skew_modifier = 1,
                      include_sub_warps = True,
                      debug = False):
    

    warpings = int((min(shape)**0.5)*warp_count_modifier)
    warp_mean = (min(shape)**0.5)*warp_mean_modifier
    warp_std = (min(shape)**0.5)*warp_std_modifier
    skew_range = (-warp_skew_modifier,warp_skew_modifier)

    if include_sub_warps:
        sub_warpings = int(warpings**2)
        sub_warp_mean = warp_mean*0.5
        sub_warp_std = warp_std*0.5

    if debug:
            print(locals().items())


    mat = np.zeros(shape)

    warping_points = sample_matrix_points(shape = mat.shape, num_points = warpings)
    mat = add_2d_skew_gaussian(mat, 
                               warping_points, 
                               scale=warp_std, 
                               amplitude=warp_mean, 
                               skew_range=skew_range)
    if include_sub_warps:
        sub_warping_points = sample_matrix_points(shape = mat.shape, num_points = sub_warpings)
        mat = add_2d_skew_gaussian(mat, 
                                   sub_warping_points, 
                                   scale=sub_warp_std, 
                                   amplitude=sub_warp_mean, 
                                   skew_range=skew_range)

    
    # remove this and make paramtric
    matrix_min = mat.min()
    matrix_max = mat.max()
    mat = (mat - matrix_min) / (matrix_max - matrix_min)

    
    mat = mat*dc_dist*3 + dc_dist

    return mat


def dist_mat_maker(cluster_sizes = [], warp_count_modifier = 1, warp_mean_modifier= 1, warp_std_modifier = 1, warp_skew_modifier = 3, debug = False):


    cluster_list = []
    density = 1
    min_points = 5

    for cluster_size in cluster_sizes:  # mkae this better
        tmp_cluster = make_cluster(cluster_size,
                                   relative_density = 1,
                                   warp_count_modifier = warp_count_modifier,
                                   warp_mean_modifier= warp_mean_modifier,
                                   warp_std_modifier = warp_std_modifier,
                                   warp_skew_modifier = warp_skew_modifier,
                                   include_sub_warps = True,
                                   sub_warp_modifier = 3, 
                                   rescale_zero = 10,
                                   include_null_waps = False,
                                   null_warp_count_modifier = 1,
                                   debug=debug)
        cluster_list.append(tmp_cluster)
        
    while len(cluster_list) > 1:
        idx1, idx2 = np.random.choice(len(cluster_list), size=2, replace=False)
        
        # 2. Extract and remove them from cluster_list (pop larger index first to keep indices valid)
        first_idx, second_idx = sorted([idx1, idx2], reverse=True)
        cluster2 = cluster_list.pop(first_idx)
        cluster1 = cluster_list.pop(second_idx)
        
        selected_clusters = [cluster1, cluster2]
    
        new_dc = max(selected_clusters[0][1], selected_clusters[1][1])
        new_matrix = block_diag(selected_clusters[0][0], selected_clusters[1][0])
    
        fill_shape = (selected_clusters[0][0].shape[0], selected_clusters[1][0].shape[1])
            
        new_matrix[
            0 : selected_clusters[0][0].shape[0], 
            selected_clusters[0][0].shape[1] : selected_clusters[0][0].shape[1] + selected_clusters[1][0].shape[1]
        ] = make_intercluster(fill_shape, 
                              dc_dist = new_dc,  
                              warp_count_modifier = warp_count_modifier, 
                              warp_mean_modifier= warp_mean_modifier, 
                              warp_std_modifier = warp_std_modifier, 
                              warp_skew_modifier = warp_skew_modifier,
                              include_sub_warps = True,
                              debug = debug)
    
        cluster_list.append((new_matrix, new_dc))

    mat = cluster_list[0][0]

    mat[np.tril_indices(mat.shape[0], k=-1)] = 0
    mat = mat + mat.T
    
    return mat