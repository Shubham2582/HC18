def custom_collate_fn(batch):
        """
        Custom collate function to handle possible dimension inconsistencies.
        Ensures all tensors in the batch have the same shape before stacking.
        """
        if isinstance(batch[0], dict):
            # Handle dictionary batch
            result = {}
            for key in batch[0].keys():
                if key in ['image', 'mask']:
                    # Check if all tensors have the same shape
                    shapes = [b[key].shape for b in batch]
                    if len(set([tuple(s) for s in shapes])) > 1:
                        # Shapes are inconsistent, print warning
                        print(f"Warning: Inconsistent shapes for {key}: {shapes}")
                        
                        # Find most common shape for this key
                        from collections import Counter
                        shape_counter = Counter([tuple(s) for s in shapes])
                        most_common_shape = shape_counter.most_common(1)[0][0]
                        
                        # Reshape all tensors to the most common shape
                        for i, b in enumerate(batch):
                            if tuple(b[key].shape) != most_common_shape:
                                # Reshape tensor to the most common shape
                                batch[i][key] = b[key].view(most_common_shape)
                
                # Stack or collect values depending on type
                if key in ['image', 'mask']:
                    result[key] = torch.stack([b[key] for b in batch])
                elif key == 'filename':
                    result[key] = [b[key] for b in batch]
                elif key == 'pixel_size':
                    result[key] = torch.tensor([b[key] for b in batch])
                else:
                    # Default handling
                    result[key] = [b[key] for b in batch]
            
            return result
        else:
            # Default to standard collate if not dictionary
            from torch.utils.data.dataloader import default_collate
            return default_collate(batch)