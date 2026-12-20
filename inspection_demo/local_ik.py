"""Elbow candidates for the installed NERO arm, never a motion command.

Use the same shoulder, wrist and mount geometry as Pick.approach_plan. The
rounded URDF poses differ from ideal right angles. MoveIt must verify FK,
collision clearance and interpolation of each complete proposed path.
"""
import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_model import ARM_JOINTS, build_model


def rotz(angles):
    return Rotation.from_euler('z', angles).as_matrix()


def candidates(goal, tcp_z_mm, bounds, current):
    """Enumerate both shoulder branches around the elbow circle for one tool yaw."""
    a, b = .310, .27001
    shoulder = np.array([0., 0., .138])
    wrist = goal[:3, 3] - goal[:3, 2] * (.031 + .013 + tcp_z_mm/1000)
    delta = wrist - shoulder
    d = np.linalg.norm(delta)
    if not abs(a-b) < d < a+b:
        return []
    direction = delta / d
    along = (a*a - b*b + d*d) / (2*d)
    radius = math.sqrt(max(0., a*a - along*along))
    tangent = np.cross(direction, [0., 0., 1.])
    if not np.linalg.norm(tangent):
        return []
    tangent /= np.linalg.norm(tangent)
    radial = np.cross(tangent, direction)
    # Sample the free elbow rotation. No joint angle is clipped to a limit.
    phi = np.linspace(-math.pi, math.pi, 72, endpoint=False)[:, None]
    upper = along*direction + radius*(radial*np.cos(phi) + tangent*np.sin(phi))
    upper = np.tile(upper, (2,1))
    sign = np.repeat([1.,-1.], len(phi))
    q1 = np.arctan2(-sign*upper[:,1], -sign*upper[:,0])
    q2 = np.arctan2(sign*np.linalg.norm(upper[:,:2],axis=1), upper[:,2])
    bend = np.array([[-1.,0.,0.], [0.,0.,-1.], [0.,-1.,0.]])
    r3 = rotz(q1) @ bend @ rotz(q2) @ bend
    fore = np.einsum('ni,nij->nj', delta-upper, r3)
    q3 = np.arctan2(-fore[:,1],-fore[:,0])
    q4 = np.arctan2(np.linalg.norm(fore[:,:2],axis=1),fore[:,2])
    twist = np.array([[0.,-1.,0.], [0.,0.,-1.], [1.,0.,0.]])
    r5 = r3 @ rotz(q3) @ bend @ rotz(q4) @ twist
    half = math.pi/2
    mount = Rotation.from_euler('xyz', [-half,0.,-half]).as_matrix() @ rotz(-half/2)
    wrist_rot = r5.transpose(0,2,1) @ goal[:3,:3] @ mount.T
    q5 = np.arctan2(wrist_rot[:,1,2],wrist_rot[:,0,2])
    q6 = np.arctan2(wrist_rot[:,2,2],np.linalg.norm(wrist_rot[:,:2,2],axis=1))
    end = Rotation.from_euler('x',half).as_matrix()
    roll = (rotz(q5) @ twist @ rotz(q6) @ end).transpose(0,2,1) @ wrist_rot
    q7 = np.arctan2(roll[:,1,0], roll[:,0,0])
    joints = np.column_stack([q1,q2,q3,q4,q5,q6,q7])
    lo, hi = np.asarray(bounds).T
    joints = joints[np.all((lo <= joints) & (joints <= hi), axis=1)]
    margin = np.min(np.minimum(hi-joints, joints-lo)/(hi-lo), axis=1)
    distance = np.linalg.norm((joints-current)/(hi-lo), axis=1)
    # Prefer interior joint solutions without unnecessarily long travel from HOME.
    return sorted(zip(margin/(1+distance), joints), key=lambda row: -row[0])


@lru_cache(maxsize=1)
def model_bounds():
    model = build_model()
    return tuple(tuple(float(model.find(f"joint[@name='{j}']/limit").get(k))
                       for k in ('lower','upper')) for j in ARM_JOINTS)


def symmetric_grip(p, g, cfg):
    """Change opposing contacts only on a square footprint or a standing regular hexagon.

    Prefer the observed axis on a tie. A taught yaw correction belongs to a specific
    contact pair. Never swap that pair or rotate a lying prism or a rectangle.
    """
    if p.pick_trim[3]:
        return p
    if g.family == 'H' and p.observation['posture'] == 'upright':
        offsets = (60, -60)
    elif g.family == 'B' and g.width_mm == g.length_mm:
        offsets = (90,)
    else:
        return p

    def score(proposal):
        scores = []
        home = np.deg2rad(cfg['home_deg'])
        for goal in (proposal.pose(), proposal.pose(True)):
            leg = []
            for z in (p.xyz_mm[2], g.tcp_z_mm, g.lift_z_mm):
                goal[2,3] = z / 1000
                choices = candidates(goal, cfg['tcp_z_mm'], model_bounds(), home)
                if not choices:
                    break
                leg.append(choices[0][0])
            else:
                scores.append(min(leg))
        return max(scores, default=0.)

    return max([p]+[replace(p, yaw=p.yaw+math.radians(a)) for a in offsets], key=score)
