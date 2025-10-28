import h5py
import numpy as np

def load_h5_data(file_path):
    """
    Load and explore the contents of an h5 file.
    
    Args:
        file_path (str): Path to the h5 file
    """
    print(f"Loading h5 file: {file_path}")
    print("-" * 60)
    
    with h5py.File(file_path, 'r') as f:
        print("\nKeys in the h5 file:")
        print(list(f.keys()))
        print("\n")
        
        # Recursively print all datasets and their shapes
        def print_structure(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"Dataset: {name}")
                print(f"  Shape: {obj.shape}")
                print(f"  Dtype: {obj.dtype}")
                print(f"  Size: {obj.size}")
                print()
        
        print("Structure of the h5 file:")
        print("-" * 60)
        f.visititems(print_structure)
        
        # Load all datasets into a dictionary
        data = {}
        for key in f.keys():
            if isinstance(f[key], h5py.Dataset):
                data[key] = f[key][()]
                print(f"Loaded '{key}' with shape {data[key].shape}")
        
        return data

if __name__ == "__main__":
    # Load the h5 file
    file_path = "handwritten_math_symbols.h5"
    
    try:
        data = load_h5_data(file_path)
        
        print("\n" + "=" * 60)
        print("Data successfully loaded!")
        print("=" * 60)
        print(f"\nAvailable keys: {list(data.keys())}")
        
        # Print sample information about each dataset
        for key, value in data.items():
            print(f"\n{key}:")
            print(f"  Type: {type(value)}")
            print(f"  Shape: {value.shape if hasattr(value, 'shape') else 'N/A'}")
            if hasattr(value, 'dtype'):
                print(f"  Dtype: {value.dtype}")
            
            # Print a sample of the data if it's small enough
            if hasattr(value, 'shape'):
                if value.size <= 10:
                    print(f"  Data: {value}")
                elif len(value.shape) == 1 and value.shape[0] <= 10:
                    print(f"  Sample: {value[:5]}")
                elif len(value.shape) > 1:
                    print(f"  Sample (first item): {value[0] if len(value) > 0 else 'Empty'}")
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
    except Exception as e:
        print(f"Error loading file: {e}")

