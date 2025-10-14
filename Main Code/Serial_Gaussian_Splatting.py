import numpy as np

def gaussian_splatting(points, colors, opacities, conic_matrices, image_size=(512, 512), eps_T=1e-3):
    """
    Depth-in-order alpha blending for Gaussian splatting (simplified).

    Args:
        points: (N, 2) array of 2D Gaussian centers (x, y) in pixel coordinates.
        colors: (N, 3) array of RGB color values for each Gaussian [0,1].
        opacities: (N,) array of base opacities (oiw).
        conic_matrices: (N, 3) array representing each conic [oixx, oiyy, oixy].
        image_size: (H, W) output image resolution.
        eps_T: early termination threshold for accumulated transmittance.

    Returns:
        (H, W, 3) rendered RGB image.
    """
    H, W = image_size
    image = np.zeros((H, W, 3), dtype=np.float32)

    # Sort Gaussians by depth (optional if you have z)
    # For now, assume pre-sorted front-to-back

    for px in range(W):
        for py in range(H):
            C = np.zeros(3)
            T = 1.0

            # Find Gaussians overlapping pixel (simplified: all are checked)
            for i in range(len(points)):
                # Compute pixel offset
                dx = px - points[i, 0]
                dy = py - points[i, 1]

                oixx, oiyy, oixy = conic_matrices[i]
                oiw = opacities[i]

                # Compute exponent (Gaussian falloff)
                power = -0.5 * (oixx * dx**2 + oiyy * dy**2 + 2 * oixy * dx * dy)
                alpha_i = oiw * np.exp(power)

                # Accumulate color using transmittance
                Ci = colors[i]
                C += T * alpha_i * Ci
                T *= (1 - alpha_i)

                # Early termination
                if T < eps_T:
                    break

            image[py, px] = C

    return np.clip(image, 0, 1)