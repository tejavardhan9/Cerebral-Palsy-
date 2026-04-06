import numpy as np

def angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ba = a - b
    bc = c - b
    
    # Calculate cosine of angle
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cosine = np.clip(cosine, -1.0, 1.0)
    
    # Convert to degrees
    return np.degrees(np.arccos(cosine))

def analyze_posture(kps):
    """
    Analyze posture from keypoints
    kps format: [[y1, x1, confidence1], [y2, x2, confidence2], ...]
    """
    # Keypoint indices (COCO format)
    NOSE = 0
    LEFT_SHOULDER = 5
    LEFT_ELBOW = 7
    LEFT_WRIST = 9
    RIGHT_SHOULDER = 6
    RIGHT_ELBOW = 8
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16
    
    # Initialize with default values
    results = {
        "left_arm_angle": 0.0,
        "right_arm_angle": 0.0,
        "left_leg_angle": 0.0,
        "right_leg_angle": 0.0,
        "head_tilt": 0.0,
        "torso_angle": 0.0,
        "symmetry_difference": 0.0
    }
    
    try:
        # Convert to numpy array if not already
        kps = np.array(kps)
        
        # Calculate left arm angle (shoulder-elbow-wrist)
        if len(kps) > LEFT_WRIST:
            la = angle(kps[LEFT_SHOULDER][:2], 
                      kps[LEFT_ELBOW][:2], 
                      kps[LEFT_WRIST][:2])
            results["left_arm_angle"] = round(float(la), 2)
        
        # Calculate right arm angle
        if len(kps) > RIGHT_WRIST:
            ra = angle(kps[RIGHT_SHOULDER][:2], 
                      kps[RIGHT_ELBOW][:2], 
                      kps[RIGHT_WRIST][:2])
            results["right_arm_angle"] = round(float(ra), 2)
        
        # Calculate left leg angle (hip-knee-ankle)
        if len(kps) > LEFT_ANKLE:
            ll = angle(kps[LEFT_HIP][:2], 
                      kps[LEFT_KNEE][:2], 
                      kps[LEFT_ANKLE][:2])
            results["left_leg_angle"] = round(float(ll), 2)
        
        # Calculate right leg angle
        if len(kps) > RIGHT_ANKLE:
            rl = angle(kps[RIGHT_HIP][:2], 
                      kps[RIGHT_KNEE][:2], 
                      kps[RIGHT_ANKLE][:2])
            results["right_leg_angle"] = round(float(rl), 2)
        
        # Calculate head tilt: angle between nose and shoulder midpoint
        if len(kps) > RIGHT_SHOULDER:
            nose_x = kps[NOSE][1]; nose_y = kps[NOSE][0]
            mid_sx = (kps[LEFT_SHOULDER][1] + kps[RIGHT_SHOULDER][1]) / 2.0
            mid_sy = (kps[LEFT_SHOULDER][0] + kps[RIGHT_SHOULDER][0]) / 2.0
            dx = nose_x - mid_sx; dy = mid_sy - nose_y
            tilt = abs(np.degrees(np.arctan2(dx, dy + 1e-6)))
            results["head_tilt"] = round(float(np.clip(tilt, 0, 45)), 2)

        # Calculate torso angle: tilt of hip line in degrees (0 = level hips)
        if len(kps) > RIGHT_HIP:
            dx = kps[RIGHT_HIP][1] - kps[LEFT_HIP][1]
            dy = kps[RIGHT_HIP][0] - kps[LEFT_HIP][0]
            ang = abs(np.degrees(np.arctan2(dy, dx + 1e-6)))
            if ang > 90: ang = 180 - ang
            results["torso_angle"] = round(float(np.clip(ang, 0, 45)), 2)
        
        # Calculate symmetry difference
        results["symmetry_difference"] = round(abs(results["left_arm_angle"] - results["right_arm_angle"]), 2)
    
    except Exception as e:
        print(f"Error in posture analysis: {e}")
    
    return results