"""Reference preprocessing; author must supply original calibration/settings."""
import cv2
import numpy as np
def frame(image, width=640,height=480, *, sharpness_min,clahe_clip,clahe_grid,mean,std, camera_matrix=None, distortion=None):
    if image is None or image.ndim!=3: raise ValueError("Expected BGR image")
    if (camera_matrix is None)!=(distortion is None): raise ValueError("Provide both lens calibration arrays")
    if camera_matrix is not None: image=cv2.undistort(image,camera_matrix,distortion)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray,cv2.CV_64F).var()<sharpness_min: raise ValueError("Frame rejected by sharpness criterion")
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(clipLimit=clahe_clip,tileGridSize=tuple(clahe_grid)).apply(lab[:,:,0])
    rgb=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    x=cv2.resize(rgb,(width,height)).astype("float32")/255
    std=np.asarray(std,dtype="float32")
    if np.any(std<=0): raise ValueError("Invalid training normalization")
    return ((x-np.asarray(mean,dtype="float32"))/std).transpose(2,0,1)
