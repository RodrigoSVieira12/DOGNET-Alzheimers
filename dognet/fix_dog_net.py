"""
This file contains modifications to fix the dimension mismatch in DOGNet.
The problem appears to be in the gaussian.py file where the amplitude tensor
doesn't match the expected dimensions.
"""

import os
import re

def fix_gaussians_get_filter(path_to_file="dognet/gaussians.py"):
    """
    Fixes the get_filter method in gaussians.py to handle dimension mismatch.
    """
    # First check if file exists
    if not os.path.exists(path_to_file):
        print(f"Error: File not found at {path_to_file}")
        return False
    
    try:
        # Read the file
        with open(path_to_file, "r") as f:
            content = f.read()
        
        # Find and modify the get_filter method
        # Using a more flexible pattern to match the method
        pattern = r"def get_filter\(self\):(.*?)(?=^\s*def |^\s*@|\Z)"
        match = re.search(pattern, content, re.DOTALL | re.MULTILINE)
        
        if not match:
            print("Could not find get_filter method in the file.")
            return False
            
        method_content = match.group(1)
        
        print("Current get_filter implementation:")
        print(method_content)
        
        # Modify the method
        new_method = """def get_filter(self):
        s = self.s
        # Make sure amplitude tensor is correctly broadcasted
        # Reshape amplitude to match dimensions expected by the filter
        amplitude = self.amplitude.view(-1, 1, 1, 1)
        
        # Calculate filters and ensure dimensions match
        filters = amplitude * (-(self.xes + self.yes)/(2* s.view(-1, 1, 1) ** 2)).exp()
        return filters
"""
        
        # Replace the method in the content
        updated_content = content.replace(match.group(0), "def get_filter(self):" + new_method)
        
        # Write the updated content back to the file
        with open(path_to_file, "w") as f:
            f.write(updated_content)
        
        print("\nUpdated get_filter method with proper dimension handling.")
        return True
        
    except Exception as e:
        print(f"Error fixing gaussians.py: {e}")
        return False

def fix_network_init(path_to_file="dognet/networks.py"):
    """
    Fixes the SimpleIsotropic network initialization to ensure proper dimensions.
    """
    if not os.path.exists(path_to_file):
        print(f"Error: File not found at {path_to_file}")
        return False
    
    try:
        # Read the file
        with open(path_to_file, "r") as f:
            content = f.read()
        
        # Find the SimpleIsotropic class
        pattern = r"class SimpleIsotropic\(.*?\):(.*?)(?=^\s*class |\Z)"
        match = re.search(pattern, content, re.DOTALL | re.MULTILINE)
        
        if not match:
            print("Could not find SimpleIsotropic class in the file.")
            return False
            
        class_content = match.group(1)
        
        # Find the __init__ method
        init_pattern = r"def __init__\(self, n_channels, kernel_size, sigma_init=4\.?, learn_amplitude=True, return_intermediate=False\):(.*?)(?=^\s*def |^\s*@|\Z)"
        init_match = re.search(init_pattern, class_content, re.DOTALL | re.MULTILINE)
        
        if not init_match:
            print("Could not find __init__ method in SimpleIsotropic class.")
            return False
            
        print("Current SimpleIsotropic initialization:")
        print(init_match.group(0))
        
        # Modify the init method
        new_init = """def __init__(self, n_channels, kernel_size, sigma_init=4., learn_amplitude=True, return_intermediate=False):
        super(SimpleIsotropic, self).__init__()
        
        # Use n_channels correctly in the conv layer
        self.conv1 = dogs.DoG2DIsotropic(n_channels, kernel_size, sigma_init=sigma_init, learn_amplitude=learn_amplitude)
        
        # Ensure proper dimension handling between layers
        # The number of output channels from conv1 should match the input channels for conv2
        self.conv2 = nn.Conv2d(n_channels * 4, 2, kernel_size=1)  # Using n_channels * 4 as each filter produces 4 outputs
        
        self.return_intermediate = return_intermediate
"""
        
        # Replace the init method
        updated_class_content = class_content.replace(init_match.group(0), new_init)
        updated_content = content.replace(match.group(0), "class SimpleIsotropic(nn.Module):" + updated_class_content)
        
        # Write the updated content back to the file
        with open(path_to_file, "w") as f:
            f.write(updated_content)
        
        print("\nUpdated SimpleIsotropic initialization with proper dimension handling.")
        return True
        
    except Exception as e:
        print(f"Error fixing networks.py: {e}")
        return False

def fix_dogs_implementation(path_to_file="dognet/dogs.py"):
    """
    Fixes the implementation in dogs.py to ensure proper dimension handling.
    """
    if not os.path.exists(path_to_file):
        print(f"Error: File not found at {path_to_file}")
        return False
    
    try:
        # Read the file
        with open(path_to_file, "r") as f:
            content = f.read()
        
        # Find the DoG2DIsotropic class
        pattern = r"class DoG2DIsotropic\(.*?\):(.*?)(?=^\s*class |\Z)"
        match = re.search(pattern, content, re.DOTALL | re.MULTILINE)
        
        if not match:
            print("Could not find DoG2DIsotropic class in the file.")
            return False
            
        class_content = match.group(1)
        
        # Find the __init__ method
        init_pattern = r"def __init__\(self, n_channels, kernel_size, sigma_init=4\.?, learn_amplitude=True\):(.*?)(?=^\s*def |^\s*@|\Z)"
        init_match = re.search(init_pattern, class_content, re.DOTALL | re.MULTILINE)
        
        if not init_match:
            print("Could not find __init__ method in DoG2DIsotropic class.")
            return False
            
        print("Current DoG2DIsotropic initialization:")
        print(init_match.group(0))
        
        # Modify the init method
        new_init = """def __init__(self, n_channels, kernel_size, sigma_init=4., learn_amplitude=True):
        super(DoG2DIsotropic, self).__init__()
        
        # Creating Gaussian filters
        self.A = gaussians.Gaussian2DIsotropic(kernel_size, n_channels, sigma_init=sigma_init)
        self.B = gaussians.Gaussian2DIsotropic(kernel_size, n_channels, sigma_init=sigma_init*1.6)
        
        # Ensure amplitude parameters match n_channels
        if learn_amplitude:
            self.amplitude = nn.Parameter(torch.ones(n_channels))
        else:
            self.register_buffer('amplitude', torch.ones(n_channels))
            
        self.learn_amplitude = learn_amplitude
"""
        
        # Replace the init method
        updated_class_content = class_content.replace(init_match.group(0), new_init)
        
        # Find the forward method
        forward_pattern = r"def forward\(self, x\):(.*?)(?=^\s*def |^\s*@|\Z)"
        forward_match = re.search(forward_pattern, updated_class_content, re.DOTALL | re.MULTILINE)
        
        if not forward_match:
            print("Could not find forward method in DoG2DIsotropic class.")
            return False
            
        # Modify the forward method
        new_forward = """def forward(self, x):
        # Get filters with proper dimensions
        filters = self.get_filter()
        
        # Apply filters with proper broadcasting
        # Reshape filters if needed to match input dimensions
        n_channels = x.shape[1]
        batch_size = x.shape[0]
        
        # Ensure filters have the right shape
        if filters.shape[0] != n_channels:
            # Reshape or broadcast filters to match input channels
            filters = filters.repeat(n_channels // filters.shape[0], 1, 1)
        
        # Apply convolution with proper dimensions
        out = F.conv2d(x, filters, padding=filters.shape[-1]//2)
        return out
"""
        
        # Replace the forward method
        updated_class_content = updated_class_content.replace(forward_match.group(0), new_forward)
        updated_content = content.replace(match.group(0), "class DoG2DIsotropic(nn.Module):" + updated_class_content)
        
        # Write the updated content back to the file
        with open(path_to_file, "w") as f:
            f.write(updated_content)
        
        print("\nUpdated DoG2DIsotropic implementation with proper dimension handling.")
        return True
        
    except Exception as e:
        print(f"Error fixing dogs.py: {e}")
        return False

def fix_dognet():
    """
    Main function to fix the DOGNet implementation by addressing dimension issues.
    """
    print("Fixing DOGNet implementation...")
    
    # Fix all relevant files
    fixed_gaussians = fix_gaussians_get_filter()
    fixed_network = fix_network_init()
    fixed_dogs = fix_dogs_implementation()
    
    if fixed_gaussians and fixed_network and fixed_dogs:
        print("\nAll fixes have been applied successfully!")
        print("Try running your code again with these modifications.")
    else:
        print("\nSome fixes could not be applied. Please check the error messages.")
    
    return fixed_gaussians and fixed_network and fixed_dogs

if __name__ == "__main__":
    fix_dognet()