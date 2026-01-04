import numpy as np
import os
import pandas as pd

def interpolate_tracks(input_path, output_path, max_gap=30):
    """
    Fills gaps in tracks using linear interpolation.
    
    Args:
        input_path: Path to the tracking result txt file.
        output_path: Path to save the interpolated result.
        max_gap: Maximum number of frames to interpolate.
    """
    # Load data
    # VisDrone format: frame_id, track_id, x, y, w, h, score, cat, trunc, occ
    try:
        data = pd.read_csv(input_path, header=None)
    except pd.errors.EmptyDataError:
        print("[WARN] Input file is empty.")
        return

    if data.empty:
        print("[WARN] No data to interpolate.")
        return

    # Rename columns for easier handling
    data.columns = ['frame_id', 'track_id', 'x', 'y', 'w', 'h', 'score', 'cat', 'trunc', 'occ']
    
    # Sort by track_id and frame_id
    data = data.sort_values(['track_id', 'frame_id'])
    
    interpolated_data = []
    
    # Process each track
    for track_id, group in data.groupby('track_id'):
        # Reindex to full frame range for this track to identify gaps
        min_frame = group['frame_id'].min()
        max_frame = group['frame_id'].max()
        
        # Create a complete index of frames for this track
        full_range = np.arange(min_frame, max_frame + 1)
        group = group.set_index('frame_id').reindex(full_range)
        
        # Interpolate x, y, w, h
        group['x'] = group['x'].interpolate(method='linear', limit=max_gap, limit_direction='both')
        group['y'] = group['y'].interpolate(method='linear', limit=max_gap, limit_direction='both')
        group['w'] = group['w'].interpolate(method='linear', limit=max_gap, limit_direction='both')
        group['h'] = group['h'].interpolate(method='linear', limit=max_gap, limit_direction='both')
        
        # Fill other columns
        group['track_id'] = track_id
        group['score'] = group['score'].fillna(method='ffill') # Carry forward score
        group['cat'] = group['cat'].fillna(method='ffill')
        group['trunc'] = group['trunc'].fillna(0)
        group['occ'] = group['occ'].fillna(0)
        
        # Drop rows that couldn't be interpolated (e.g., if gap > max_gap)
        # However, pandas interpolate keeps NaNs if limit is exceeded. We drop them.
        group = group.dropna(subset=['x', 'y', 'w', 'h'])
        
        # Reset index to get frame_id back as a column
        group = group.reset_index().rename(columns={'index': 'frame_id'})
        
        interpolated_data.append(group)
        
    # Combine all tracks
    if not interpolated_data:
        print("[WARN] No data after interpolation.")
        return

    result = pd.concat(interpolated_data)
    
    # Sort back by frame_id and track_id
    result = result.sort_values(['frame_id', 'track_id'])
    
    # Save
    # Ensure integers for IDs
    result['frame_id'] = result['frame_id'].astype(int)
    result['track_id'] = result['track_id'].astype(int)
    result['cat'] = result['cat'].astype(int)
    result['trunc'] = result['trunc'].astype(int)
    result['occ'] = result['occ'].astype(int)
    
    with open(output_path, 'w') as f:
        for _, row in result.iterrows():
            f.write(f"{int(row['frame_id'])},{int(row['track_id'])},{row['x']:.2f},{row['y']:.2f},{row['w']:.2f},{row['h']:.2f},{row['score']:.4f},{int(row['cat'])},{int(row['trunc'])},{int(row['occ'])}\n")
            
    print(f"[INFO] Interpolated results saved to {output_path}")

if __name__ == '__main__':
    # Run on the existing ByteTrack result
    seq_name = 'uav0000086_00000_v'
    input_path = fr'D:\nptel_project\runs\botsort\{seq_name}.txt'
    output_path = fr'D:\nptel_project\runs\botsort\{seq_name}_interp.txt'
    
    if os.path.exists(input_path):
        interpolate_tracks(input_path, output_path)
    else:
        print(f"[ERR] Input file not found: {input_path}")
