from __future__ import division
import sys
import os

sys.path.insert(0, 'C:/Users/Lenovo/Downloads/dognet-master')

import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from skimage.io import imsave

from skimage.measure import label, regionprops
from matplotlib_scalebar.scalebar import ScaleBar
from skimage.transform import rescale
import dognet
import pandas as pd

import torch
from torch.autograd import Variable

net = dognet.DeepIsotropic(3, 11, 4, 3, learn_amplitude=False)

def load_annotation(path, scale, synapses_indexes=None):
    anno = np.load(path)['collman15v2_annotation']
    layer = []
    for i in range(anno.shape[0]):
        pt = []
        props = regionprops(anno[i])
        for p in props:
            if (synapses_indexes is not None):
                if (p.label in synapses_indexes):
                    pt.append(np.array(p.centroid)*scale)
            else:
                pt.append(np.array(p.centroid)*scale)
        layer.append(pt)
    return layer

collman = np.load('C:\\Users\\Lenovo\\Downloads\\dognet-master\\datasets\\collman15\\collman_large.npy')
b = load_annotation('C:\\Users\\Lenovo\\Downloads\\dognet-master\\datasets\\collman15\\collman15v2_annotation.npz', 0.05)

from skimage.draw import disk
def make_labels(img, xs, ys, radius=5):
    labels = np.zeros(img.shape[1:])
    for xv, yv in zip(xs, ys):
        rr, cc = disk((yv, xv), radius, shape=labels.shape)
        
        labels[rr, cc] = 1
    return labels

# Train set
def make_training_set(labels, indexes):
    train_images = []
    train_labels = []
    for i in indexes:
        d = make_labels(collman[:, 0], np.array(labels[i])[:, 0], np.array(labels[i])[:, 1])
        train_images.append(collman[:, i-2:i+2].mean(axis=1))
        train_labels.append(d)
    return train_images, train_labels

def inference(net, image, get_inter=False):
    x = np.expand_dims(image, 0)
    vx = Variable(torch.from_numpy(x).float())
    if torch.cuda.is_available():
        vx = vx.cuda()
        
    res, inter = net(vx)
    if get_inter:
        return res.data.cpu().numpy(), inter.data.cpu().numpy()
    return res.data.cpu().numpy()

# Train model
if torch.cuda.is_available():
    print('with CUDA')
    net = net.cuda()
else:
    print('CUDA is not detected, running on CPU. Take a cup of tea or coffee.')

# Train the model
train_images, train_labels = make_training_set(b, range(2, 5))
net, errors = dognet.train_routine(net, dognet.create_generator(train_images, train_labels), n_iter=3000, margin=5)

# Create output directory if it doesn't exist
output_dir = "C:/Users/Lenovo/Downloads/dognet-master/results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Process the dataset for visualization
name = 'collman'
req_channels = [b'collman15v2_Synapsin647', b'collman15v2_VGluT1_647', b'collman15v2_PSD95_488']
dm = []

print("Processing Collman15 dataset with visualization")
for slice_num in range(2, 25):
    # Average the 4 slices around the center slice
    x = collman[:, slice_num-2:slice_num+2].mean(axis=1)
    
    # Run inference
    y = inference(net, x)
    
    try:
        # Create a probability map
        prob_img = (y[0, 0] - y[0, 0].min()) / (y[0, 0].max() - y[0, 0].min()) * 255
        prob_img = prob_img.astype(np.uint8)
        
        # Save the probability map
        imsave(f"C:/Users/Lenovo/Downloads/dognet-master/results/collman_prob_{slice_num}.png", prob_img)
        
        # Create a visual localization of synapses on the original image
        # Get binary mask of regions above threshold
        binary_mask = (y[0, 0] > 0.06).astype(np.int32)
        labeled_mask = label(binary_mask)
        props = regionprops(labeled_mask)
        
        # Extract centroids from the properties
        if len(props) > 0:
            xx = []
            yy = []
            for p in props:
                if p.area > 1:  # Only consider regions with area > 1
                    xx.append(p.centroid[0])
                    yy.append(p.centroid[1])
            
            if len(xx) > 0:
                # Create RGB visualization
                pic = x[:3].transpose(1, 2, 0)
                pic = np.copy(pic)
                
                # Normalize image for better visualization
                pic[pic > 0.5] = 0.5
                pic = (pic - np.min(pic, (0, 1))) / (np.max(pic, (0, 1)) - np.min(pic, (0, 1)))
                
                # Mark synapse locations with yellow crosses
                for x_coord, y_coord in zip(xx, yy):
                    x_int = int(x_coord)
                    y_int = int(y_coord)
                    
                    # Draw a small yellow cross at each synapse location
                    # Vertical line of the cross
                    if 0 <= x_int-1 < pic.shape[0] and 0 <= x_int+2 < pic.shape[0] and 0 <= y_int < pic.shape[1]:
                        pic[x_int-1:x_int+2, y_int, 0] = 1
                        pic[x_int-1:x_int+2, y_int, 1] = 1
                        pic[x_int-1:x_int+2, y_int, 2] = 0
                    
                    # Horizontal line of the cross
                    if 0 <= x_int < pic.shape[0] and 0 <= y_int-1 < pic.shape[1] and 0 <= y_int+2 < pic.shape[1]:
                        pic[x_int, y_int-1:y_int+2, 0] = 1
                        pic[x_int, y_int-1:y_int+2, 1] = 1
                        pic[x_int, y_int-1:y_int+2, 2] = 0
                
                pic = (pic * 255).astype(np.uint8)
                imsave(f"C:/Users/Lenovo/Downloads/dognet-master/results/collman_loc_{slice_num}.png", pic)
                
                # Extract descriptors for each channel
                for c in range(len(req_channels)):
                    desc = dognet.extract_descriptor(x[c], xx, yy, 10, get_gaussian=dognet.get_gaussian)
                    dm += [[slice_num, req_channels[c]] + d for d in desc]
            else:
                print(f"No valid synapses found in slice {slice_num}")
        else:
            print(f"No synapses found in slice {slice_num}")
            
    except Exception as e:
        print(f"Error processing slice {slice_num}: {str(e)}")

# Save the descriptors to CSV
if len(dm) > 0:
    dm = np.array(dm)
    d = {'fov': dm[:, 0], 'marker': dm[:, 1], 'x': dm[:, 2], 'y': dm[:, 3], 'A': dm[:, 4], 'L1': dm[:, 5],
         'L2': dm[:, 6], 'sigmax2': dm[:, 7], 'sigmay2': dm[:, 8], 'sigmaxy': dm[:, 9], 'angle': dm[:, 10],
         'x_dog': dm[:, 11], 'y_dog': dm[:, 12]}
    df = pd.DataFrame(data=d)
    df.to_csv(f"{output_dir}/{name}.csv")
    print(f"Successfully processed {len(dm)} synapses across {len(set(dm[:, 0]))} slices")
else:
    print("No synapses were detected. Cannot create DataFrame.")
    columns = ['fov', 'marker', 'x', 'y', 'A', 'L1', 'L2', 'sigmax2', 'sigmay2', 'sigmaxy', 'angle', 'x_dog', 'y_dog']
    df = pd.DataFrame(columns=columns)
    df.to_csv(f"C:/Users/Lenovo/Downloads/dognet-master/results/collman.csv")

print("Visualization pipeline completed!")

