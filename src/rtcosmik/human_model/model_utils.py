"""Fitting the human model to a person.

Segment frames built from the landmarks, scaling of the model to the person
(:func:`scale_human_model`), and registration of the landmarks on its segments
(:func:`mks_registration`, following ``SGTS_MKS_MAPPING``).
"""
import pinocchio as pin
import numpy as np 
from typing import List, Dict
import logging 
LOGGER = logging.getLogger(__name__)

SGTS_JOINTS_CALIB_MAPPING = {
    "pelvis": ["root_joint"],
    "right_upperleg": ["right_hip_Z"],
    "right_lowerleg": ["right_knee_Z"],
    "right_foot": ["right_ankle_Z"],
    "left_upperleg": ["left_hip_Z"],
    "left_lowerleg": ["left_knee_Z"],
    "left_foot": ["left_ankle_Z"],
    "thorax": ["middle_thoracic_Z"],
    "torso": ["right_clavicle_joint_X", "left_clavicle_joint_X"],
    "head": ["middle_cervical_Z"],
    "right_upperarm": ["right_shoulder_Z"],
    "right_lowerarm": ["right_elbow_Z"],
    "right_hand": ["right_wrist_Z"],
    "left_upperarm": ["left_shoulder_Z"],
    "left_lowerarm": ["left_elbow_Z"],
    "left_hand": ["left_wrist_Z"],
}

SGTS_MKS_MAPPING = {
     "head":      ["Nose", "Head", "REar", "LEar", "REye", "LEye"],     
     "pelvis":    ['RPSI','LPSI','RASI','LASI','T11'],    
     "torso":     ['RSHO', 'LSHO'],
     "thorax":     ['C7', 'T6'], 
     "right_upperarm": ['RMELB','RELB'],    
     "right_lowerarm": ['RMWRI','RWRI'],    
     "right_hand":     ['RTHU', 'RMID', 'RPIN'],    
     "left_upperarm": ['LMELB','LELB'],     
     "left_lowerarm": ['LMWRI','LWRI'],
     "left_hand":     ['LTHU', 'LMID', 'LPIN'],          
     "right_upperleg":    ['RKNE','RMKNE'],                
     "right_lowerleg":    ['RMANK','RANK'],             
     "right_foot":     ['RTOE','R5MHD','RHEE'],     
     "left_upperleg":    ['LKNE','LMKNE'],                
     "left_lowerleg":    ['LMANK','LANK'],              
     "left_foot":     ['LTOE','L5MHD','LHEE'],       
    }


#Function that takes as input a matrix and orthogonalizes it
#Its mainly used to orthogonalize rotation matrices constructed by hand
def orthogonalize_matrix(matrix:np.ndarray)->np.ndarray:
    """The rotation matrix nearest to ``matrix`` (by SVD, determinant +1)."""
    # Perform Singular Value Decomposition
    U, _, Vt = np.linalg.svd(matrix)
    # Reconstruct the orthogonal matrix
    orthogonal_matrix = U @ Vt
    # Ensure the determinant is 1
    if np.linalg.det(orthogonal_matrix) < 0:
        U[:, -1] *= -1
        orthogonal_matrix = U @ Vt
    return orthogonal_matrix


def _joint_landmarks(mks_positions, side, joint):
    """A limb joint's middle, and the vector between its two landmarks.

    Args:
        mks_positions (dict): marker name -> (3,) position.
        side (str): 'R' or 'L'.
        joint (str): 'ELB', 'WRI', 'KNE' or 'ANK'; an 'M' before it names the
            medial landmark, as in 'RMKNE'.

    Returns:
        tuple: the middle, and the vector towards the person's right (standing,
        palms forward), both (3,).
    """
    lateral, medial = mks_positions[side + joint], mks_positions[side + "M" + joint]
    return (lateral + medial)/2.0, (lateral - medial if side == 'R' else medial - lateral)


def _limb_pose(origin, end, to_right):
    """4x4 pose of a limb's segment, all arguments (3,): at ``origin``, Y from
    ``end`` up to it, Z towards the person's right (``to_right``), X forward."""
    Y = (origin - end)/np.linalg.norm(origin - end)
    X = np.cross(Y, to_right/np.linalg.norm(to_right))
    pose = np.eye(4)
    pose[:3, :3] = orthogonalize_matrix(np.column_stack([X, Y, np.cross(X, Y)]))
    pose[:3, 3] = origin
    return pose


def get_upperarm_pose(mks_positions, side):
    """4x4 pose of an upper arm (``side`` 'R' or 'L'), at the shoulder's centre:
    0.17 times the shoulders' width under the shoulder's landmark, along the torso."""
    shoulders_width = np.linalg.norm(mks_positions['LSHO'] - mks_positions['RSHO'])
    down = get_torso_pose(mks_positions)[:3, :3] @ np.array([0.0, -0.17*shoulders_width, 0.0])
    elbow, to_right = _joint_landmarks(mks_positions, side, 'ELB')
    return _limb_pose(mks_positions[side + 'SHO'] + down, elbow, to_right)


def get_lowerarm_pose(mks_positions, side):
    """4x4 pose of a lower arm (``side`` 'R' or 'L'), at the elbow's middle."""
    elbow, _ = _joint_landmarks(mks_positions, side, 'ELB')
    wrist, to_right = _joint_landmarks(mks_positions, side, 'WRI')
    return _limb_pose(elbow, wrist, to_right)


def get_hand_pose(mks_positions, side):
    """4x4 pose of a hand (``side`` 'R' or 'L'), at the wrist's middle."""
    wrist, to_right = _joint_landmarks(mks_positions, side, 'WRI')
    return _limb_pose(wrist, mks_positions[side + 'MID'], to_right)


def get_upperleg_pose(mks_positions, side, gender):
    """4x4 pose of a thigh (``side`` 'R' or 'L'), at the hip's centre: ratios of
    the ASIS's distance, by ``gender``, behind, under and beside their middle."""
    back, under, beside = (0.3, 0.37, 0.361) if gender == 'm' else (0.3, 0.336, 0.372)
    offset = np.array([-back, -under, beside if side == 'R' else -beside])
    pelvis = get_virtual_pelvis_pose(mks_positions)
    asis_distance = np.linalg.norm(mks_positions['RASI'] - mks_positions['LASI'])
    knee, to_right = _joint_landmarks(mks_positions, side, 'KNE')
    return _limb_pose(pelvis[:3, 3] + pelvis[:3, :3] @ (offset*asis_distance), knee, to_right)


def get_lowerleg_pose(mks_positions, side):
    """4x4 pose of a shank (``side`` 'R' or 'L'), at the knee's middle."""
    knee, to_right = _joint_landmarks(mks_positions, side, 'KNE')
    ankle, _ = _joint_landmarks(mks_positions, side, 'ANK')
    return _limb_pose(knee, ankle, to_right)


def get_foot_pose(mks_positions, side):
    """4x4 pose of a foot (``side`` 'R' or 'L'), at the ankle's middle: X from the
    heel to the middle of the toe and the fifth metatarsal, Z towards the person's
    right, Y up."""
    ankle, to_right = _joint_landmarks(mks_positions, side, 'ANK')
    X = (mks_positions[side + 'TOE'] + mks_positions[side + '5MHD'])/2.0 - mks_positions[side + 'HEE']
    X = X/np.linalg.norm(X)
    Y = np.cross(to_right/np.linalg.norm(to_right), X)
    pose = np.eye(4)
    pose[:3, :3] = orthogonalize_matrix(np.column_stack([X, Y, np.cross(X, Y)]))
    pose[:3, 3] = ankle
    return pose


#get_virtual_pelvis_pose, used to get thigh pose
def get_virtual_pelvis_pose(mks_positions):
    """
    Calculate the pelvis pose matrix from  marker positions.
    The function computes the pelvis pose based on the positions of specific markers.
    It first determines the center points of the PSIS and ASIS markers, then calculates
    the X, Y, and Z axes of the pelvis coordinate system. Finally, it constructs the 
    pose matrix and ensures it is orthogonal.
    Parameters:
    mks_positions (dict): A dictionary containing the positions of the  markers.
                                The keys include 'RPSI', 'LPSI', 'RASI', 
                                'LASI'.
    Returns:
    numpy.ndarray: A 4x4 pose matrix representing the pelvis pose.
    """

    pose = np.eye(4,4)
    X, Y, Z = [], [], []
    center_PSIS = []
    center_ASIS = []

    center_PSIS = (mks_positions['RPSI'] + mks_positions['LPSI']).reshape(3,1)/2.0
    center_ASIS = (mks_positions['RASI'] + mks_positions['LASI']).reshape(3,1)/2.0

    X = center_ASIS - center_PSIS
    X = X/np.linalg.norm(X)
    Z = mks_positions['RASI'] - mks_positions['LASI']
    Z = Z/np.linalg.norm(Z)
    Y = np.cross(Z, X, axis=0)
    Z = np.cross(X, Y, axis=0)

    pose[:3,0] = X.reshape(3,)
    pose[:3,1] = Y.reshape(3,)
    pose[:3,2] = Z.reshape(3,)
    pose[:3,3] = center_ASIS.reshape(3,)
    pose[:3,:3] = orthogonalize_matrix(pose[:3,:3])
    return pose


def get_pelvis_pose(mks_positions):
    """
    Calculate the pelvis pose matrix from  marker positions.
    The function computes the pelvis pose based on the positions of specific markers.
    It first determines the center points of the PSIS and ASIS markers, then calculates
    the X, Y, and Z axes of the pelvis coordinate system. Finally, it constructs the 
    pose matrix and ensures it is orthogonal.
    Parameters:
    mks_positions (dict): A dictionary containing the positions of the  markers.
                                The keys include 'RPSI', 'LPSI', 'RASI', 
                                'LASI'.
    Returns:
    numpy.ndarray: A 4x4 pose matrix representing the pelvis pose.
    """
    pose = np.eye(4,4)
    center_PSIS = (mks_positions['RPSI'] + mks_positions['LPSI']).reshape(3,1)/2.0
    center_ASIS = (mks_positions['RASI'] + mks_positions['LASI']).reshape(3,1)/2.0
    
    center_right_ASIS_PSIS = (mks_positions['RPSI'] + mks_positions['RASI']).reshape(3,1)/2.0
    center_left_ASIS_PSIS = (mks_positions['LPSI'] + mks_positions['LASI']).reshape(3,1)/2.0

    X = center_ASIS - center_PSIS
    X = X/np.linalg.norm(X)
    Z = center_right_ASIS_PSIS - center_left_ASIS_PSIS
    Z = Z/np.linalg.norm(Z)
    Y = np.cross(Z, X, axis=0)
    Z = np.cross(X, Y, axis=0)


    pose[:3,0] = X.reshape(3,)
    pose[:3,1] = Y.reshape(3,)
    pose[:3,2] = Z.reshape(3,)
    pose[:3,3] = ((center_right_ASIS_PSIS + center_left_ASIS_PSIS)/2.0).reshape(3,)
    pose[:3,:3] = orthogonalize_matrix(pose[:3,:3])

    return pose

def get_thorax_pose(mks_positions, gender='m', subject_height= 1.80):
    """
    Calculate the thorax pose matrix from marker positions.
    The thoracic joint lies on the line from the pelvis to the middle of the
    shoulders, the abdomen's length above the pelvis (a ratio of the subject's
    height, by gender); this does not depend on the frame the markers are in.
    The axes are the pelvis's: X from the mid-PSIS to the mid-ASIS, Z to the
    right, Y up, orthogonalized.
    Parameters:
    mks_positions (dict): A dictionary containing the positions of the markers.
                                The keys include 'RPSI', 'LPSI', 'RASI',
                                'LASI', 'RSHO', 'LSHO', 'C7'.
    gender (str): 'm' or 'f'.
    subject_height (float): the subject's height, in metres.
    Returns:
    numpy.ndarray: A 4x4 pose matrix representing the thorax pose.
    """
    if gender == 'm' :
        abdomen_ratio = 0.0839
    else :
        abdomen_ratio = 0.0776

    pelvis = get_pelvis_pose(mks_positions)[:3,3].reshape(3,1)
    torso = get_torso_pose(mks_positions)[:3,3].reshape(3,1)
    direction = torso - pelvis
    direction = direction / np.linalg.norm(direction)

    pose = np.eye(4,4)

    center_PSIS = (mks_positions['RPSI'] + mks_positions['LPSI']).reshape(3,1)/2.0
    center_ASIS = (mks_positions['RASI'] + mks_positions['LASI']).reshape(3,1)/2.0

    center_right_ASIS_PSIS = (mks_positions['RPSI'] + mks_positions['RASI']).reshape(3,1)/2.0
    center_left_ASIS_PSIS = (mks_positions['LPSI'] + mks_positions['LASI']).reshape(3,1)/2.0
    
    X = center_ASIS - center_PSIS
    X = X/np.linalg.norm(X)
    Z = center_right_ASIS_PSIS - center_left_ASIS_PSIS
    Z = Z/np.linalg.norm(Z)
    Y = np.cross(Z, X, axis=0)
    Z = np.cross(X, Y, axis=0)

    pose[:3,0] = X.reshape(3,)
    pose[:3,1] = Y.reshape(3,)
    pose[:3,2] = Z.reshape(3,)
    pose[:3,3] = (pelvis + direction * subject_height * abdomen_ratio).reshape(3,)
    pose[:3,:3] = orthogonalize_matrix(pose[:3,:3])

    return pose


def get_head_pose(mks_positions):
    """
    Calculate the pose of the head based on  marker positions.
    The function computes a 4x4 transformation matrix representing the pose of the head.
    The matrix includes rotation and translation components derived from the positions
    of specific markers.
    Parameters:
    mks_positions (dict): A dictionary containing the positions of  markers:
                                'C7', 'Head', 'RSHO', 'LSHO', 'REar', 'LEar', each a
                                numpy array of shape (3,).
    Returns:
    numpy.ndarray: A 4x4 transformation matrix representing the head pose.
    """

    pose = np.eye(4)
    shoulder_center = (mks_positions['RSHO'] + mks_positions['LSHO']) / 2.0

    Y = (mks_positions['Head'] - shoulder_center).reshape(3, 1)
    Y = Y / np.linalg.norm(Y)

    Z = (mks_positions['REar'] - mks_positions['LEar']).reshape(3, 1)
    Z = Z / np.linalg.norm(Z)

    X = np.cross(Y, Z, axis=0)        # X in WORLD coords
    X = X / np.linalg.norm(X)
    Z = np.cross(X, Y, axis=0)        # re-orthogonalize
    Z = Z / np.linalg.norm(Z)

    # The origin: in front of C7 by 0.7 times the ears' distance.
    ear_width = np.linalg.norm(mks_positions['REar'] - mks_positions['LEar'])
    head_center = mks_positions['C7'] + 0.70 * ear_width * X.reshape(3,)

    pose[:3, 0] = X.reshape(3,)
    pose[:3, 1] = Y.reshape(3,)
    pose[:3, 2] = Z.reshape(3,)
    pose[:3, 3] = head_center.reshape(3,)
    pose[:3, :3] = orthogonalize_matrix(pose[:3, :3])
    return pose


def get_torso_pose(mks_positions):
    """
    Calculate the torso pose matrix from  marker positions.
    The function computes a 4x4 transformation matrix representing the pose of the torso.
    The matrix includes rotation and translation components derived from the positions
    of specific markers.
    Parameters:
    mks_positions (dict): A dictionary containing the positions of  markers.
                                Expected keys are 'C7', 'RSHO', 'LSHO', 'RASI', 'LASI', 'RPSI', 'LPSI'. Each key should map to a 
                                numpy array of shape (3,).
    Returns:
    numpy.ndarray: A 4x4 transformation matrix representing the torso pose.
    """

    pose = np.eye(4,4)
    X, Y, Z, trunk_center = [], [], [], []

    trunk_center = (mks_positions['RSHO'] + mks_positions['LSHO'])/2.0 
    midhip = (mks_positions['RASI'] +
                mks_positions['LASI'] +
                mks_positions['RPSI'] +
                mks_positions['LPSI'] )/4.0

    Y = (trunk_center - midhip).reshape(3,1)
    Y = Y/np.linalg.norm(Y)
    X = (trunk_center - mks_positions['C7']).reshape(3,1)
    X = X/np.linalg.norm(X)
   
    Z = np.cross(X, Y, axis=0)
    X = np.cross(Y, Z, axis=0)

    pose[:3,0] = X.reshape(3,)
    pose[:3,1] = Y.reshape(3,)
    pose[:3,2] = Z.reshape(3,)
    pose[:3,3] = trunk_center.reshape(3,)
    pose[:3,:3] = orthogonalize_matrix(pose[:3,:3])
    return pose

def get_local_mks_positions(sgts_poses: Dict, mks_positions: Dict, sgts_mks_dict: Dict)-> Dict:
    """Each marker's position in the frame of the segment it is attached to.

    Args:
        sgts_poses (Dict): segment name -> 4x4 pose in the world, as
            :func:`construct_segments_frames` gives them.
        mks_positions (Dict): marker name -> 3x1 position in the world.
        sgts_mks_dict (Dict): segment name -> the names of the markers attached to it.

    Returns:
        Dict: marker name -> 3x1 position in its segment's frame; markers whose
        segment has no pose are left out.
    """
    mks_local_positions = {}

    for segment, markers in sgts_mks_dict.items():
        # Get the segment's transformation matrix
                 
        if segment in sgts_poses:
            segment_pose = sgts_poses[segment]
       
            # Compute the inverse of the segment's transformation matrix
            segment_pose_inv = np.eye(4,4)
            segment_pose_inv[:3,:3] = np.transpose(segment_pose[:3,:3])
            segment_pose_inv[:3,3] = -np.transpose(segment_pose[:3,:3]) @ segment_pose[:3,3]
            for marker in markers:
                if marker in mks_positions:
                    # Get the marker's global position
                    marker_global_pos = np.append(mks_positions[marker], 1)  # Convert to homogeneous coordinates
                    marker_local_pos_hom = segment_pose_inv @ marker_global_pos  # Transform to local coordinates
                    marker_local_pos = marker_local_pos_hom[:3]  # Convert back to 3x1 coordinates
                     
                    if marker not in mks_local_positions:
                        # Store the local position in the dictionary
                        mks_local_positions[marker] = marker_local_pos

    return mks_local_positions

#: Each segment's parent in the model's kinematic tree; the pelvis is its base.
SEGMENT_PARENTS = {
    "thorax": "pelvis", "torso": "thorax", "head": "thorax",
    "right_upperarm": "torso", "left_upperarm": "torso",
    "right_lowerarm": "right_upperarm", "left_lowerarm": "left_upperarm",
    "right_hand": "right_lowerarm", "left_hand": "left_lowerarm",
    "right_upperleg": "pelvis", "left_upperleg": "pelvis",
    "right_lowerleg": "right_upperleg", "left_lowerleg": "left_upperleg",
    "right_foot": "right_lowerleg", "left_foot": "left_lowerleg",
}


def get_local_segments_positions(sgts_poses: Dict) -> Dict:
    """Each segment's origin in its parent's frame (:data:`SEGMENT_PARENTS`).

    Args:
        sgts_poses (Dict): segment name -> 4x4 pose in the world, as
            :func:`construct_segments_frames` gives them.

    Returns:
        Dict: segment name -> (3,) position in its parent's frame; the pelvis,
        the base, has none, and neither has a segment whose parent is missing
        (its markers were not all seen).
    """
    return {segment: (np.linalg.inv(sgts_poses[parent]) @ sgts_poses[segment]
                      @ np.array([0, 0, 0, 1]))[:3]
            for segment, parent in SEGMENT_PARENTS.items()
            if segment in sgts_poses and parent in sgts_poses}

def construct_segments_frames(mks_positions, gender='m', subject_height=1.80): 
    """
    Constructs a dictionary of segment poses from  marker positions.
    Args:
        mks_positions (dict): A dictionary containing the positions of  markers.
        gender, subject_height: the person's: the thorax and the thighs depend on them.
    Returns:
        dict: A dictionary where keys are segment names (e.g., 'torso', 'right_upperarm')
        and values are the corresponding poses; a segment whose markers are not
        all present is left out.
    """
    
    # Check if all required markers are in the dataset for each segment
    sgts_poses = {}
    
    def maybe_add_pose(segment_name, marker_list, compute_func, *args):
        if all(m in mks_positions for m in marker_list):
            sgts_poses[segment_name] = compute_func(mks_positions, *args)

    trunk = ['RSHO', 'LSHO', 'RASI', 'LASI', 'RPSI', 'LPSI', 'C7']
    maybe_add_pose("head", ['RSHO', 'LSHO', 'C7', 'Head', 'REar', 'LEar'], get_head_pose)
    maybe_add_pose("torso", trunk, get_torso_pose)
    maybe_add_pose("thorax", trunk, get_thorax_pose, gender, subject_height)
    maybe_add_pose("pelvis", ['RPSI', 'LPSI', 'RASI', 'LASI'], get_pelvis_pose)

    for name, side in (("right", 'R'), ("left", 'L')):
        elbow, wrist, knee, ankle = ([side + joint, side + 'M' + joint]
                                     for joint in ('ELB', 'WRI', 'KNE', 'ANK'))
        maybe_add_pose(f"{name}_upperarm", ['LSHO', 'RSHO', *elbow], get_upperarm_pose, side)
        maybe_add_pose(f"{name}_lowerarm", [*elbow, *wrist], get_lowerarm_pose, side)
        maybe_add_pose(f"{name}_hand", [*wrist, side + 'MID'], get_hand_pose, side)
        maybe_add_pose(f"{name}_upperleg", ['RASI', 'LASI', *knee], get_upperleg_pose, side, gender)
        maybe_add_pose(f"{name}_lowerleg", [*knee, *ankle], get_lowerleg_pose, side)
        maybe_add_pose(f"{name}_foot", [*ankle, side + 'TOE', side + '5MHD', side + 'HEE'],
                       get_foot_pose, side)
    return sgts_poses


#: Which joint each marker frame hangs off. Module level so the OCP
#: generator can register the same frames without needing a capture.
MKS_COSMIK_2_JOINTS = {
    "RASI":  "root_joint",
    "LASI":  "root_joint",
    "RPSI":  "root_joint",
    "LPSI":  "root_joint",

    "C7":    "middle_thoracic_Y",
    "T11":   "middle_lumbar_X",
    "T6":    "middle_thoracic_Y",
    "RSHO":  "right_clavicle_joint_X",
    "LSHO":  "left_clavicle_joint_X",

    "RELB":  "right_shoulder_Y",
    "LELB":  "left_shoulder_Y",
    "RMELB": "right_shoulder_Y",
    "LMELB": "left_shoulder_Y",

    "RWRI":  "right_elbow_Y",
    "LWRI":  "left_elbow_Y",
    "RMWRI": "right_elbow_Y",
    "LMWRI": "left_elbow_Y",

    "RTHU": "right_wrist_X",
    "LTHU": "left_wrist_X",
    "RMID": "right_wrist_X",
    "LMID": "left_wrist_X",
    "RPIN": "right_wrist_X",
    "LPIN": "left_wrist_X",

    "RKNE":   "right_hip_Y",
    "LKNE":   "left_hip_Y",
    "RMKNE":  "right_hip_Y",
    "LMKNE":  "left_hip_Y",

    "RANK":   "right_knee_Z",
    "LANK":   "left_knee_Z",
    "RMANK":  "right_knee_Z",
    "LMANK":  "left_knee_Z",

    "R5MHD":  "right_ankle_X",
    "L5MHD":  "left_ankle_X",
    "RTOE":   "right_ankle_X",
    "LTOE":   "left_ankle_X",
    "RHEE":   "right_ankle_X",
    "LHEE":   "left_ankle_X",

    "Nose": "middle_cervical_Y",
    "Head": "middle_cervical_Y",
    "REar": "middle_cervical_Y",
    "LEar": "middle_cervical_Y",
    "REye": "middle_cervical_Y",
    "LEye": "middle_cervical_Y",
}


def scale_human_model(model, mks_dict, gender='m', subject_height=1.80):
    """
    Scale the segment lengths of a human Pinocchio model, and only them.

    Parameters
    ----------
    model : pin.Model
        The Pinocchio kinematic model.
    
    mks_dict : dict
        Dictionary of 3D markers expressed in the world frame.

    gender: str
        Gender of the person, either m for male or f for female
    
    subject_height: float
        Height of the person in meters


    Returns
    -------
    model : pin.Model
        The updated model with scaled joint placements.

    """
    local_segments_positions = get_local_segments_positions(construct_segments_frames(mks_dict, gender, subject_height))

    q = pin.neutral(model)
    data = pin.Data(model)
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    
    for segment_name, joint_names in SGTS_JOINTS_CALIB_MAPPING.items():
        if segment_name not in local_segments_positions:
            continue

        for joint_name in joint_names:
            joint_id = model.getJointId(joint_name)
            if joint_id == 0:
                LOGGER.warning(f"[WARN] Joint '{joint_name}' not found in model.")
                continue

            if joint_name=="right_hip_Z" or joint_name=="left_hip_Z" or joint_name=="right_shoulder_Z" or joint_name=="left_shoulder_Z": # only 3D scaling of the model for this joints
                model.jointPlacements[joint_id].translation = local_segments_positions[segment_name]
            else:
                if model.jointPlacements[joint_id].translation[1]<0:
                    model.jointPlacements[joint_id].translation[1] = - np.linalg.norm(local_segments_positions[segment_name])
                else:
                    model.jointPlacements[joint_id].translation[1] = np.linalg.norm(local_segments_positions[segment_name])
            LOGGER.info(f"[INFO] Updated joint '{joint_name}' (ID {joint_id}) using segment '{segment_name}'")

    return model


#: Half-width of a locked joint's position window, in radians. See
#: apply_joint_locks for why this is not zero.
LOCK_HALF_WIDTH = 1e-4


def apply_joint_locks(model, locked_joints):
    """Pin the named joints to zero by collapsing their position limits.

    Some marker sets cannot observe every degree of freedom. Without markers
    beyond the wrist, or with a single one on the back, the wrist DoF are
    unobservable and the thoracic ones badly under-determined: free, they would
    absorb error and corrupt the joints that *are* observable, through the
    kinematic chain.

    Locking is done through the position limits rather than by building a reduced
    model: both IK backends already enforce the limits as box constraints, the
    limits are part of the OCP fingerprint -- so a lock change forces a
    regeneration instead of silently reusing a mismatched artefact -- and nq/nv
    stay put, which keeps every joint name, frame id and CSV column aligned with
    an unlocked run.

    The window is narrow but deliberately not zero. acados solves the QP with an
    interior-point method, and a zero-width box has no strict interior for it to
    stay inside: locking to exactly [0, 0] made 22% of frames fail with
    ACADOS_MINSTEP and dragged the per-frame p95 from 8 ms to 337 ms. At 1e-4 rad
    the joint is fixed for any practical purpose -- 0.006 degrees, tens of
    microns at the fingertip -- and the QP stays well conditioned.

    Args:
        model: the pinocchio model, modified in place.
        locked_joints: joint names to pin. Unknown names raise, because a typo
            here would silently leave a DoF free.

    Returns:
        The same model.
    """
    for name in locked_joints or []:
        if not model.existJointName(name):
            raise ValueError(
                f"cannot lock unknown joint {name!r}; "
                f"model joints are {list(model.names)[1:]}")
        joint = model.joints[model.getJointId(name)]
        span = slice(joint.idx_q, joint.idx_q + joint.nq)
        model.lowerPositionLimit[span] = -LOCK_HALF_WIDTH
        model.upperPositionLimit[span] = LOCK_HALF_WIDTH
    return model


def unobserved_joints(model, markers, locked=()):
    """The joints no tracked marker observes, which nothing in the marker cost moves.

    A joint is observed when at least one of ``markers`` sits on the segment it
    moves or further down the chain. Locked joints are left out: they are held
    at zero anyway. Only joints that nothing observes are found, not weakly
    observed ones, such as the split of the trunk's bend between the lumbar and
    thoracic joints when the lumbar segment carries no marker.

    Args:
        model: the pinocchio model, carrying a frame per marker.
        markers: names of the tracked markers.
        locked: names of the locked joints.

    Returns:
        The joint names, in model order.
    """
    carriers = set()
    for name in markers:
        if not model.existFrame(name):
            raise ValueError(f"marker {name!r} has no frame in the model")
        carriers.add(model.frames[model.getFrameId(name)].parentJoint)
    return [model.names[j] for j in range(1, model.njoints)
            if model.names[j] not in locked
            and not carriers.intersection(model.subtrees[j])]


def mks_registration(model, mks_dict, gender='m', subject_height=1.80):
    """
    Registers marker frames to a Pinocchio model using a hardcoded marker->joint mapping.

    Parameters
    ----------
    model : pin.Model
        The Pinocchio kinematic model.
    
    mks_dict : dict
        Dictionary of 3D markers expressed in the world frame.

    gender: str
        Gender of the person, either m for male or f for female
    
    subject_height: float
        Height of the person in meters

    Returns
    -------
    model : pin.Model
        The updated Pinocchio model with additional frames corresponding to the markers.
    """

    sgts_mks_dict=SGTS_MKS_MAPPING

    mks_local_positions=get_local_mks_positions(construct_segments_frames(mks_dict, gender, subject_height), mks_dict, sgts_mks_dict)
    

    inertia = pin.Inertia.Zero()

    for segment, marker_names in sgts_mks_dict.items():
        for marker_name in marker_names:
            # Get joint name from hardcoded mapping
            joint_name = MKS_COSMIK_2_JOINTS[marker_name]

            # Joint and its attached frame
            joint_id = model.getJointId(joint_name)
            parent_frame_id = model.joints[joint_id].id

            # Local position in that joint frame
            trans = np.array(mks_local_positions[marker_name]).reshape(3)
            frame_placement = pin.SE3(np.eye(3), trans)

            frame = pin.Frame(
                marker_name,          # frame name
                joint_id,             # parent joint id
                parent_frame_id,      # parent frame id
                frame_placement,      # SE3 (local in parent joint frame)
                pin.FrameType.OP_FRAME,
                inertia
            )

            model.addFrame(frame, False)

    return model

def recalibrate_marker_frames_in_joint_space(model, q_ref: np.ndarray, mks_dict: Dict[str, np.ndarray], marker_names: List[str]):
    """
    After a first IK gave a plausible configuration q_ref, recompute each marker local offset
    in its parent joint frame so that the marker frame matches the measured marker position at q_ref.

    This is the key to get rid of the "bootstrap" bias coming from segment-frame construction.

    Parameters
    ----------
    model : pin.Model
    q_ref : np.ndarray
        Reference configuration (output of a first IK).
    mks_dict : dict[str, np.ndarray]
        Marker positions in world, same frame as forward kinematics.
    marker_names : list[str]
        Markers to recalibrate (typically settings.marker_names).

    Returns
    -------
    pin.Model
    """
    data = pin.Data(model)
    pin.forwardKinematics(model, data, q_ref)
    pin.updateFramePlacements(model, data)

    for name in marker_names:
        if name not in mks_dict:
            continue
        try:
            fid = model.getFrameId(name)
        except Exception:
            continue
        if fid < 0 or fid >= model.nframes or model.frames[fid].name != name:
            continue

        parent_joint = model.frames[fid].parentJoint
        oMj = data.oMi[parent_joint]
        p_world = np.asarray(mks_dict[name], dtype=float).reshape(3)

        # p_local = R^T (p_world - t)
        p_local = oMj.rotation.T @ (p_world - oMj.translation)
        model.frames[fid].placement.translation = p_local

    return model
