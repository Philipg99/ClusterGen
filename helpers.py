import numpy as np
import skdim
import time
import pandas as pd


def points_to_distance_matrix(X):
    """
    Compute the pairwise Euclidean distance matrix from coordinates.
    X: array of shape (n_points, n_dims)
    """
    # Using broadcasting for fast computation
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    D = np.sqrt(np.sum(diff**2, axis=2))
    return D


def test_all_id_estimators(X, verbose=False):
    """
    Runs all major skdim estimators on the input data X, 
    times their execution (optional), and plots the results.
    
    Parameters:
    -----------
    X : array-like
        The input data to estimate intrinsic dimension for.
    verbose : bool, default=False
        If True, tracks/prints the execution time and intrinsic dimension tables.
    """
    # Initialize estimators with default parameters
    # Note: Some like DANCo or MiND_ML can be slow on very large datasets
    estimators = {
        # "CorrInt": skdim.id.CorrInt(), mem constrained
        # "DANCo": skdim.id.DANCo(), # most cited, perf limied
        # "ESS": skdim.id.ESS(), # too slow
        # "FisherS": skdim.id.FisherS(), danco is better
        # "KNN": skdim.id.KNN(), in accurate
        "lPCA": skdim.id.lPCA(), # not for this type of data
        # "MADA": skdim.id.MADA(), slow for large n
        "MiND_ML": skdim.id.MiND_ML(), # good
        "MLE": skdim.id.MLE(), # good
        # "MOM": skdim.id.MOM(),
        # "TLE": skdim.id.TLE(), danco is better
        "TwoNN": skdim.id.TwoNN() # good
    }
    
    results = {}
    
    if verbose:
        print(f"Testing {len(estimators)} estimators on data with shape {X.shape}...")
        print("-" * 55)
        print(f"{'Method':<12} | {'Estimated ID':<15} | {'Time (seconds)'}")
        print("-" * 55)
    
    for name, est in estimators.items():
        if verbose:
            # Start the timer only if verbose is requested
            start_time = time.perf_counter()
        
        # Fit and transform the data
        id_val = est.fit_transform(X)
        
        # Store the mean result
        mean_id_val = np.mean(id_val)
        results[name] = mean_id_val
        
        if verbose:
            # Stop the timer and calculate elapsed time
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            # Print the timing and result for this method
            print(f"{name:<12} | {mean_id_val:<15.4f} | {elapsed_time:.4f}")

    if verbose:
        print("-" * 55)

    # Convert to DataFrame for easier plotting
    df_res = pd.DataFrame({method: [val] for method, val in results.items()})
    
    # Sort the columns by their values
    df_res = df_res.reindex(sorted(df_res.columns, key=lambda x: df_res[x].values[0]), axis=1)
    
    if verbose:
        # Calculate the mean of the estimated IDs
        mean_id = df_res.iloc[0].mean()
        print(f"\nOverall Mean Estimated ID: {mean_id:.4f}")
    
    return df_res


def sample_hypersphere(points: np.ndarray, k: int, radius: float = 1.0, surface_only: bool = True) -> np.ndarray:
    """
    Replaces each n-dimensional point with k points sampled from a hypersphere 
    of a specified radius centered around the original point.
    
    Args:
        points (np.ndarray): An (m, n) array of m original points in n-dimensional space.
        k (int): Number of points to sample per original point.
        radius (float): The radius of the hypersphere. Defaults to 1.0.
        surface_only (bool): If True, samples on the surface. If False, samples volume.
                             
    Returns:
        np.ndarray: An (m * k, n) array containing the new sampled points.
    """
    m, n = points.shape
    
    # 1. Generate normal deviates for all new points
    normal_deviates = np.random.randn(m * k, n)
    
    # 2. Calculate the Euclidean norm (length) of each vector
    norms = np.linalg.norm(normal_deviates, axis=1, keepdims=True)
    norms[norms == 0] = 1.0 
    
    # 3. Normalize vectors to unit length (radius = 1)
    unit_vectors = normal_deviates / norms
    
    # 4. If volume sampling is requested, apply the uniform volume distribution
    if not surface_only:
        random_radii = np.random.rand(m * k, 1) ** (1.0 / n)
        unit_vectors *= random_radii
        
    # 5. Scale the vectors to the target radius
    unit_vectors *= radius

    # 6. Repeat each original point k times
    repeated_points = np.repeat(points, k, axis=0)
    
    # 7. Translate the vectors to the original points
    new_points = repeated_points + unit_vectors
    
    return new_points
    
def get_max_dim_95_range(points):
    pts_array = np.asarray(points)
    
    # 1. Get the 2.5th and 97.5th percentiles for each dimension (axis=0)
    p25 = np.percentile(pts_array, 2.5, axis=0)
    p975 = np.percentile(pts_array, 97.5, axis=0)
    
    # 2. Calculate the robust range for each dimension
    ranges_per_dim = p975 - p25
    
    # 3. Return the maximum robust range found among all dimensions
    return np.max(ranges_per_dim)