import h5py

with h5py.File('models/oldModel.h5', 'r') as f:
    print("Keys:", list(f.keys()))
    if 'model_weights' in f:
        for key in f['model_weights'].keys():
            print(f"Layer: {key}")
            layer_group = f['model_weights'][key]
            if hasattr(layer_group, 'keys'):
                for sub in layer_group.keys():
                    sub_group = layer_group[sub]
                    if hasattr(sub_group, 'keys'):
                        for param in sub_group.keys():
                            shape = sub_group[param].shape
                            print(f"  {param}: {shape}")
                    else:
                        print(f"  {sub}: no params")