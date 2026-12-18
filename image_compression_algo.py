import numpy as np
import matplotlib.pyplot as plt
from utils import *
from base_functions import *

# Load an image
original_img = plt.imread('K-Means-Image-Compression/data/parrot.png')

# Visualizing the image
plt.imshow(original_img)
plt.show()

print("Shape of original_img is:", original_img.shape)

# Divide by 255 so that all values are in the range 0 - 1 (not needed for PNG files)
# original_img = original_img / 255
# Reshape the image into an m x 3 matrix where m = number of pixels
# (in this case m = 128 x 128 = 16384)
# Each row will contain the Red, Green and Blue pixel values
# This gives us our dataset matrix X_img that we will use K-Means on.

X_img = np.reshape(original_img, (original_img.shape[0] * original_img.shape[1], 3))

# Run your K-Means algorithm on this data
K = 16 #number of color pallettes
max_iters = 15

# Using the function we have implemented
initial_centroids = kMeans_init_centroids(X_img, K)

# Run K-Means - this can take a couple of minutes depending on K and max_iters
centroids, idx = run_kMeans(X_img, initial_centroids, max_iters)

print("Shape of idx:", idx.shape)
print("Closest centroid for the first five elements:", idx[:5])

# Plot the colors of the image and mark the centroids
plot_kMeans_RGB(X_img, centroids, idx, K)

# Visualize the colors selected
show_centroid_colors(centroids)

# Find the closest centroid of each pixel
idx = find_closest_centroids(X_img, centroids)

# Replace each pixel with the color of the closest centroid
X_recovered = centroids[idx, :] 

# Reshape image into proper dimensions
X_recovered = np.reshape(X_recovered, original_img.shape) 

fig, ax = plt.subplots(1,2, figsize=(16,16))
plt.axis('off')

# Display original image
ax[0].imshow(original_img)
ax[0].set_title('Original Image')
ax[0].set_axis_off()



# Display compressed image
ax[1].imshow(X_recovered)
ax[1].set_title('Compressed Image with %d colours'%K)
ax[1].set_axis_off()

fig.text(0.1,0.02,"The original image required 24 bits (i.e. 8 bits x 3 channels in RGB encoding) for each one of the  128*128 pixel locations, resulting in total size of  128*128*24=393,216 bits.\n\n"
         "The new representation requires some overhead storage in form of a dictionary of 16 colors, each of which require 24 bits, but the image itself then only requires 4 bits per pixel location.\n\n"
         "The final number of bits used is therefore  16*24 + 128*128*4=65,920 bits, which corresponds to compressing the original image by about a factor of 6.")

plt.show()

