from zipfile import error
import numpy as np
import math
from numpy.polynomial.chebyshev import chebfit, chebval, chebder
from scipy.constants import c

def usage():
    print('-----The calc baseline model-----')
    print('-----The Main Function is the orbit_interp-----')
    print('-----The version 1.0  2025.12.20 -----')
    print('-----The Author  GexYuu-----')
    print('-----Good Luck-----')
# ==================== read the parms ====================
def get_parameter(First_param, file_name, format_flag=1, Second_param=None, Third_param=None):
    Read_contine_flag = 0
    orbit_info = ""
    value = None

    for line in open(file_name):
        if format_flag == 1:
            if not (line.find(First_param)):
                index = line.find(':')
                value = (line[(index + 1):].strip(' \n\t'))
                return value

        if format_flag == 2:
            if not (line.find(Second_param)):
                Read_contine_flag = 1
            if (Read_contine_flag == 1) and (not (line.find(First_param))):
                index = line.find(':')
                value = (line[(index + 1):].strip(' \n\t'))
            if (not (line.find(Third_param))):
                Read_contine_flag = 0
                return value

        if format_flag == 3:
            if not (line.find(First_param)):
                index = line.find(':')
                pixel_time = (line[(index + 1):].strip(' \n\t')).split(' ')[1].split(':')
                return pixel_time

        if format_flag == 4:  #
            if not (line.find(First_param)):
                index = line.find(':')
                value = int(line[(index + 1):].strip(' \n\t'))
                Read_contine_flag = 1
                continue
            if (Read_contine_flag >= 1):
                orbit_info = orbit_info + line
                Read_contine_flag = Read_contine_flag + 1
                if (Read_contine_flag == (value + 1)):
                    return orbit_info

        if format_flag == 5:
            if not (line.find(First_param)):
                index = line.find(':')
                value = int(line[(index + 1):].strip(' \n\t'))
                Read_contine_flag = 1
                continue
            if (Read_contine_flag >= 1):
                orbit_info = orbit_info + line
                Read_contine_flag = Read_contine_flag + 1
                if (Read_contine_flag == (value + 2)):
                    return orbit_info

        if format_flag == 6:
            if not (line.find(First_param)):
                Read_contine_flag = 1
                continue
            if (Read_contine_flag >= 1):
                orbit_info = orbit_info + line
                Read_contine_flag = Read_contine_flag + 1
                nofCoef = 0.5 * ((int(Second_param) + 1) ** 2 + int(Second_param) + 1)
                if (Read_contine_flag == int(nofCoef + 1)):
                    return orbit_info

    return value


def lph2xyz(line, pixel, norm_orbit_line, resfile, height):
    # $$ initialization
    MAXITER = 19900
    CRITERPOS = 1.0e-16
    # WGS84 Elliposid:
    ellipsoid = [6378137.0, 6356752.3141]
    num_points = np.array([line]).shape[0]
    xyz = np.zeros((num_points, 3))
    # $$$ parameter of the image
    tr1 = float(get_parameter('Range_time_to_first_pixel (2way) (ms)', resfile, 1)) / 2000
    # tr1  = float(container['rangeTimePix'][0])/2 # one way range time [sec]
    RSR = float(get_parameter('Range_sampling_rate (computed, MHz)', resfile, 1)) * 2 * 1000000  # one way in [HZ]
    # print RSR
    centerphi = float(get_parameter('Scene_centre_latitude', resfile, 1))
    centerlambda = float(get_parameter('Scene_centre_longitude', resfile, 1))
    SOL = 299792458
    # $$$ reference surace: WGS84
    ell_a = ellipsoid[0]  # semimajor of the ellipsoid
    ell_b = ellipsoid[1]  # semiminor of the ellipsoid
    ell_e2 = (ell_a ** 2 - ell_b ** 2) / ell_a ** 2  # squared first eccentricity(derived)
    # $$$ ell_e2b=(ell_a^2-ell_b^2)/ell_b^2;  % squared second eccentricity(derived)

    # $$$ [lat,long,h] of scene center to [x,y,z]
    h = height  # this is only for initial values
    centerphi = centerphi * numpy.pi / 180
    centerlambda = centerlambda * numpy.pi / 180

    Ncenter = ell_a / np.sqrt(1 - ell_e2 * (numpy.sin(centerphi) ** 2));  # eccentricity
    scenecenterx = (Ncenter + h) * numpy.cos(centerphi) * numpy.cos(centerlambda);
    scenecentery = (Ncenter + h) * numpy.cos(centerphi) * numpy.sin(centerlambda);
    scenecenterz = (Ncenter + h - ell_e2 * Ncenter) * numpy.sin(centerphi);
    # print 'scenecenterx =',scenecenterx
    # print 'scenecentery =',scenecentery
    # print 'scenecenterz =',scenecenterz
    for n in range(0, num_points):  # loop through points

        posonellx = scenecenterx
        posonelly = scenecentery
        posonellz = scenecenterz
        ratime = tr1 + (pixel - 1.0) / RSR

        # get position and velocity of the satellite
        possatx = norm_orbit_line[n, 1]
        possaty = norm_orbit_line[n, 2]
        possatz = norm_orbit_line[n, 3]
        velsatx = norm_orbit_line[n, 4]
        velsaty = norm_orbit_line[n, 5]
        velsatz = norm_orbit_line[n, 6]

        equationset = np.zeros((3, 1))
        partialsxyz = np.zeros((3, 3))
        for iter in range(1, MAXITER + 1):

            # update equations and slove system
            dsat_Px = posonellx - possatx  # vector of 'satellite to P on ellipsoid'
            dsat_Py = posonelly - possaty
            dsat_Pz = posonellz - possatz

            equationset[0, 0] = -(velsatx * dsat_Px + velsaty * dsat_Py + velsatz * dsat_Pz)

            equationset[1, 0] = -(dsat_Px * dsat_Px + dsat_Py * dsat_Py + dsat_Pz * dsat_Pz - (SOL * ratime) ** 2)

            equationset[2, 0] = -((posonellx * posonellx + posonelly * posonelly) / ((ell_a + height) ** 2) + (
                        posonellz / (ell_b + height)) ** 2 - 1.0)

            partialsxyz[0, 0] = velsatx
            partialsxyz[0, 1] = velsaty
            partialsxyz[0, 2] = velsatz
            partialsxyz[1, 0] = 2 * dsat_Px
            partialsxyz[1, 1] = 2 * dsat_Py
            partialsxyz[1, 2] = 2 * dsat_Pz
            partialsxyz[2, 0] = (2 * posonellx) / ((ell_a + height) ** 2)
            partialsxyz[2, 1] = (2 * posonelly) / ((ell_a + height) ** 2)
            partialsxyz[2, 2] = (2 * posonellz) / ((ell_b + height) ** 2)

            # solve system [NOTE] orbit_normalized, otherwise close to
            # singular
            solpos = numpy.linalg.solve(partialsxyz, equationset)

            solx = solpos[0, 0]
            soly = solpos[1, 0]
            solz = solpos[2, 0]

            # update solution
            posonellx = posonellx + solx;
            posonelly = posonelly + soly;
            posonellz = posonellz + solz;

            # check convergence
            if (abs(solx) < CRITERPOS and abs(soly) < CRITERPOS and abs(solz) < CRITERPOS):
                break
            elif (iter >= MAXITER):
                MAXITER = MAXITER + 1
                # final solution: array of XYZ coordinates
        # print 'solx=',solx
        # print 'soly=',soly
        xyz[n, :] = np.array([posonellx, posonelly, posonellz]).copy()
        return xyz

# time change
def hms2sec(hmsString, convertFlag='float'):
    secString_set = hmsString.split(':')
    secString = int(secString_set[0]) * 3600 + int(secString_set[1]) * 60 + float(secString_set[2])

    if convertFlag == 'int':
        return int(secString)
    elif convertFlag == 'float':
        return float(secString)
    else:
        return int(secString)

####xyz to ell
def xyz2ell(position):
    ellipsoid = [6378137.0, 6356752.3141]
    ell_a = ellipsoid[0]
    ell_b = ellipsoid[1]

    ell_e2 = (ell_a ** 2 - ell_b ** 2) / ell_a ** 2;  # squared first eccentricity(derived)
    ell_e2b = (ell_a ** 2 - ell_b ** 2) / ell_b ** 2;  # squared second eccentricity(derived)

    posx = position[:, 0]
    posy = position[:, 1]
    posz = position[:, 2]
    # print 'posx=',posx
    r = math.sqrt(posx ** 2 + posy ** 2)
    mu = math.atan2(posz * ell_a, r * ell_b)

    sin3 = (math.sin(mu)) ** 3;
    cos3 = (math.cos(mu)) ** 3;
    phi = math.atan2((posz + ell_e2b * ell_b * sin3), (r - ell_e2 * ell_a * cos3));

    Radar_lambda = math.atan2(posy, posx)
    N = ell_a / math.sqrt(1 - ell_e2 * (math.sin(phi)) ** 2)  # for every point no
    # approx with scene.center
    height = (r / math.cos(phi)) - N

    phi_lam_height = np.zeros(3)
    phi_lam_height[0] = phi * 180 / math.pi
    phi_lam_height[1] = Radar_lambda * 180 / math.pi
    phi_lam_height[2] = height
    return phi_lam_height

## the   lon,lat,height to the  spatial position
def ell2xyz(phi, lambda_, height):
    ell_a = 6378137.0
    ell_b = 6356752.3141
    phi_rad = phi * math.pi / 180.0
    lambda_rad = lambda_ * math.pi / 180.0
    ell_e2 = (ell_a ** 2 - ell_b ** 2) / ell_a ** 2
    N = ell_a / math.sqrt(1 - ell_e2 * math.sin(phi_rad) ** 2)
    Nph = N + height
    x = Nph * math.cos(phi_rad) * math.cos(lambda_rad)
    y = Nph * math.cos(phi_rad) * math.sin(lambda_rad)
    z = (Nph - ell_e2 * N) * math.sin(phi_rad)
    return np.array([x, y, z])

### use the orbit intrp
def intrp_orbit(resfile):
    orbit_number = int(get_parameter('NUMBER_OF_DATAPOINTS', resfile, 1))
    orbit_time = np.zeros(orbit_number, dtype=np.float64)
    orbit_x = np.zeros(orbit_number, dtype=np.float64)
    orbit_y = np.zeros(orbit_number, dtype=np.float64)
    orbit_z = np.zeros(orbit_number, dtype=np.float64)
    orbit_info = get_parameter('NUMBER_OF_DATAPOINTS', resfile, 4)
    orbit_info = orbit_info.split('\n')
    if not orbit_info[0]:
        start_row = 1
    else:
        start_row = 0
    for row in range(start_row, orbit_number):
        orbit_time_position = orbit_info[row]
        parts = orbit_time_position.strip().split()
        if len(parts) >= 4:
            orbit_time[row] = np.float64(parts[0])
            orbit_x[row] = np.float64(parts[1])
            orbit_y[row] = np.float64(parts[2])
            orbit_z[row] = np.float64(parts[3])
    t_min = np.min(orbit_time)
    t_max = np.max(orbit_time)
    t_span = t_max - t_min
    t_normalized = 2.0 * (orbit_time - t_min) / t_span - 1.0
    degree = min(10, orbit_number - 2)
    try:
        coeff_x = chebfit(t_normalized, orbit_x, degree)
        coeff_y = chebfit(t_normalized, orbit_y, degree)
        coeff_z = chebfit(t_normalized, orbit_z, degree)
    except Exception as e:
        print(f"intrp_orbit warning: {e}")
        degree = min(5, orbit_number - 2)
        coeff_x = chebfit(t_normalized, orbit_x, degree)
        coeff_y = chebfit(t_normalized, orbit_y, degree)
        coeff_z = chebfit(t_normalized, orbit_z, degree)

    # print(f"Orbit fitting completed: {orbit_number} points, {degree}-order Chebyshev polynomial")

    return coeff_x, coeff_y, coeff_z, t_min, t_max, t_span

def xyz2lp(phi, lambda_, height, resfile):
    PRF = float(get_parameter('Pulse_Repetition_Frequency (computed, Hz)', resfile, 1))
    RSR = float(get_parameter('Range_sampling_rate (computed, MHz)', resfile, 1)) * 2.0 * 1e6
    Taz_start_str = get_parameter('First_pixel_azimuth_time (UTC)', resfile, 1)
    Taz_start = hms2sec(Taz_start_str.split(' ')[1])
    ta1 = Taz_start
    tr1 = float(get_parameter('Range_time_to_first_pixel (2way) (ms)', resfile, 1)) / 2000.0
    try:
        first_line = int(get_parameter('First_line (w.r.t. original_image)', resfile, 2,
                                       '*_Start_crop', '* End_crop:_NORMAL'))
        first_pixel = int(get_parameter('First_pixel (w.r.t. original_image)', resfile, 2,
                                        '*_Start_crop', '* End_crop:_NORMAL'))
    except:
        warnings("Don`t find the first_line or first_pixel")
        first_line = 1
        first_pixel = 1
    xyz = ell2xyz(phi, lambda_, height)
    t_azi, t_ran = xyz2t(xyz, resfile)
    line = first_line + PRF * (t_azi - ta1)
    pixel = first_pixel + RSR * (t_ran - tr1)
    line = np.round(line,1)
    pixel = np.round(pixel,1)

    return line[0] if line.size == 1 else line, pixel[0] if pixel.size == 1 else pixel

###calc the sateilate the position,velo and acc
def sat_state_from_chebyshev(t, coeff_x, coeff_y, coeff_z, t_range):
    t_min, t_max, t_span = t_range
    if t < t_min or t > t_max:
        print(f"Warning: Time {t} is outside the orbit range [{t_min}, {t_max}]")
        t = max(t_min, min(t, t_max))
    t_norm = 2.0 * (t - t_min) / t_span - 1.0
    coeff_vx = chebder(coeff_x)
    coeff_vy = chebder(coeff_y)
    coeff_vz = chebder(coeff_z)

    coeff_ax = chebder(coeff_vx)
    coeff_ay = chebder(coeff_vy)
    coeff_az = chebder(coeff_vz)
    pos = np.array([
        chebval(t_norm, coeff_x),
        chebval(t_norm, coeff_y),
        chebval(t_norm, coeff_z)
    ])

    scale_v = 2.0 / t_span
    vel = np.array([
        chebval(t_norm, coeff_vx) * scale_v,
        chebval(t_norm, coeff_vy) * scale_v,
        chebval(t_norm, coeff_vz) * scale_v
    ])

    scale_a = 4.0 / (t_span ** 2)
    acc = np.array([
        chebval(t_norm, coeff_ax) * scale_a,
        chebval(t_norm, coeff_ay) * scale_a,
        chebval(t_norm, coeff_az) * scale_a
    ])
    return pos, vel, acc

### spatial position to time
def xyz2t(xyz, resfile):
    MAXITER = 2**15
    CRITERPOS = 1.0e-10
    SOL = c

    if xyz.ndim == 1:
        xyz = xyz.reshape(1, -1)

    N = xyz.shape[0]
    t_azi = np.zeros(N)
    t_ran = np.zeros(N)

    tr1 = float(get_parameter('Range_time_to_first_pixel (2way) (ms)', resfile, 1)) / 2000.0
    PRF = float(get_parameter('Pulse_Repetition_Frequency (computed, Hz)', resfile, 1))
    Taz_start = hms2sec(get_parameter('First_pixel_azimuth_time (UTC)', resfile, 1).split(' ')[1])
    coeff_x, coeff_y, coeff_z, t_min, t_max, t_span = intrp_orbit(resfile)
    t_range = (t_min, t_max, t_span)
    try:
        first_line = int(get_parameter('First_line (w.r.t. original_image)', resfile, 2,
                                       '*_Start_crop', '* End_crop:_NORMAL'))
    except:
        first_line = 1

    t_start_guess = (first_line - 1) / PRF + Taz_start
    # for k in range(N):
    k=0
    ### can shift+tab
    pos = xyz[k, :]
    tazi = t_start_guess
    for iter in range(MAXITER):
        possat, velsat, accsat = sat_state_from_chebyshev(tazi, coeff_x, coeff_y, coeff_z, t_range)
        delta = pos - possat
        numerator = (velsat[0] * delta[0] + velsat[1] * delta[1] + velsat[2] * delta[2])
        denominator = (accsat[0] * delta[0] + accsat[1] * delta[1] + accsat[2] * delta[2]
                       - velsat[0] ** 2 - velsat[1] ** 2 - velsat[2] ** 2)
        if abs(denominator) < 1e-15:
            solution = 0.0
        else:
            solution = -1*numerator / denominator
        tazi = tazi + solution
        if abs(solution) <  CRITERPOS:
            doppler_term = velsat[0] * delta[0] + velsat[1] * delta[1] + velsat[2] * delta[2]
            if np.abs(doppler_term) < 1e-4:
                break
        ### can shift+tab
        t_azi[k] = tazi
        possat_final, _, _ = sat_state_from_chebyshev(t_azi[k], coeff_x, coeff_y, coeff_z, t_range)
        delta_final = pos - possat_final
        R = np.linalg.norm(delta_final)
        t_ran[k] = R / SOL
        # if k == 0 and N > 1:
        #     print(f"  The first point convergence: t_azi={t_azi[k]:.6f}s, t_ran={t_ran[k]:.6f}s, R={R:.2f}m")
    return t_azi, t_ran

def compute_look_angle_doris(sat_pos, target_pos, earth_center=np.array([0, 0, 0])):
    look_vector = target_pos - sat_pos
    vertical_vector = earth_center - sat_pos
    look_unit = look_vector / np.linalg.norm(look_vector)
    vertical_unit = vertical_vector / np.linalg.norm(vertical_vector)
    dot_product = np.dot(look_unit, vertical_unit)
    look_angle = np.arccos(dot_product)
    return look_angle

def compute_height_ambiguity(wavelength, slant_range, incidence_angle, B_perp):
    if abs(B_perp) < 1e-10:  #
        return np.inf
    height_amb = -wavelength * slant_range * np.sin(incidence_angle) / (2.0 * B_perp)
    # R_earth = 6378137.0  # 地球赤道半径(m)
    # h_amb_corrected = height_amb / (1 + slant_range * np.sin(incidence_angle) / R_earth)
    return height_amb

def compute_complete_baseline_analysis(resfile_master, resfile_slave, ref_point):
    lat, lon, height = ref_point
    ref_xyz = ell2xyz(lat, lon, height)

    # 1. image time
    t_azi_master, _ = xyz2t(ref_xyz.reshape(1, -1), resfile_master)
    t_azi_slave, _ = xyz2t(ref_xyz.reshape(1, -1), resfile_slave)


    # 2. sateilate position
    coeff_x1, coeff_y1, coeff_z1, t_min1, t_max1, t_span1 = intrp_orbit(resfile_master)
    coeff_x2, coeff_y2, coeff_z2, t_min2, t_max2, t_span2 = intrp_orbit(resfile_slave)

    t_range1 = (t_min1, t_max1, t_span1)
    t_range2 = (t_min2, t_max2, t_span2)

    sat_pos1, sat_vel1, _ = sat_state_from_chebyshev(float(t_azi_master[0]), coeff_x1, coeff_y1, coeff_z1, t_range1)
    sat_pos2, sat_vel2, _ = sat_state_from_chebyshev(float(t_azi_slave[0]), coeff_x2, coeff_y2, coeff_z2, t_range2)

    # 3. calc vector of baseline
    baseline_vector = sat_pos2 - sat_pos1  # slave to master
    B_spatial = np.linalg.norm(baseline_vector)

    # 4. calc the line of sight direction
    slant_vector = ref_xyz - sat_pos1  # slave to ground
    slant_range = np.linalg.norm(slant_vector)
    line_of_sight = slant_vector / slant_range

    # 5. calc the parallel baseline
    B_parallel = np.dot(baseline_vector, line_of_sight)
    # 6. the perp baseline
    earth_center=np.array([0, 0, 0])
    r1 = ref_xyz - sat_pos1
    r2 = ref_xyz - sat_pos2
    ### clac the theta
    theta_look = compute_look_angle_doris(sat_pos1, ref_xyz, earth_center)
    theta_look_slave = compute_look_angle_doris(sat_pos2, ref_xyz, earth_center)
    B_perp_sq = B_spatial ** 2 - B_parallel ** 2
    if B_perp_sq < 0:
        B_perp_magnitude = 0.0
    else:
        B_perp_magnitude = np.sqrt(B_perp_sq)
        if theta_look_slave < theta_look:
            B_perpendicular = B_perp_magnitude
        else:
            B_perpendicular = -B_perp_magnitude
    ###clac the Bh and Bv
    if B_parallel == 0 and B_perpendicular == 0:
        alpha = np.nan
    else:
        alpha = theta_look - np.arctan2(B_parallel, B_perpendicular)
    Bh = B_spatial * np.cos(alpha)
    Bv = B_spatial * np.sin(alpha)
    ###inc
    incidence_angle = compute_incidence_angle(sat_pos1, ref_xyz)
    ###Baseline orientation
    alpha=np.rad2deg(theta_look) - np.rad2deg(np.arctan2(B_parallel, B_perpendicular))
    ### amb
    wavelength =float(get_parameter('Radar_wavelength (m)',resfile_master,1) )
    height_ambiguity = compute_height_ambiguity(wavelength, slant_range,
                                                np.deg2rad(incidence_angle), B_perpendicular)

    ##coarea line and pixel
    line_m,pixel_m=xyz2lp(lat, lon, height,resfile_master )
    line_s,pixel_s=xyz2lp(lat, lon, height,resfile_slave )
    coarse_line=int(line_s-line_m)
    coarse_pixel=int(pixel_s-pixel_m)

    # print('Coarse line:', coarse_line)
    # print('Coarse_pixel:', coarse_pixel)

    ## calc the   Critical baseline
    #r=c/2Br=rsr/Br*spacing
    Br=get_parameter('Total_range_band_width (MHz)',resfile_master,1)
    range_resolution=c/2/float(Br)/1e6
    Critical_baseline=wavelength*slant_range*np.tan(np.deg2rad(incidence_angle))/2/range_resolution
   ##azimth range
    #prf/Ba*spacing
    prf=float(get_parameter('Pulse_Repetition_Frequency (computed, Hz)',resfile_master,1))
    if not prf :
        prf=1/float(get_parameter('Azimuth_time_interval (s)',resfile_master,1))
    Ba=float(get_parameter('Total_azimuth_band_width (Hz)',resfile_master,1))
    spacing_azimth=float(get_parameter('azimuthPixelSpacing',resfile_master,1))
    azimth_resolution=prf/Ba*spacing_azimth
    ##
    orbitconv_rad = compute_orbitconv_from_velocities(sat_pos1,sat_pos2,sat_vel1, sat_vel2)
    orbitconv_deg = np.degrees(orbitconv_rad)
    result = {
        'spatial_baseline': B_spatial,
        'parallel_baseline': B_parallel,
        'perpendicular_baseline': B_perpendicular,
        'perpendicular_magnitude': B_perp_magnitude,
        'height_ambiguity':height_ambiguity,
        'baseline_vector': baseline_vector,
        'line_of_sight': line_of_sight,
        'horizontal_baseline': Bh,
        'vertical_baseline': Bv,
        'theta_look': np.degrees(theta_look),
        'incidence_angle': incidence_angle,
        'slant_range': slant_range,
        'parallel_sign': np.sign(B_parallel),
        # 'perpendicular_sign': sign,
        'sat_positions': (sat_pos1, sat_pos2),
        'sat_velocities': (sat_vel1, sat_vel2),
        'ground_point': ref_xyz,
        'imaging_times': (float(t_azi_master[0]), float(t_azi_slave[0])),
        'time_difference': float(t_azi_slave[0]) - float(t_azi_master[0]),
        'Critical_baseline':float(Critical_baseline),
        'Slant_range_resolution':float(range_resolution),
        'Azimth_range_resolution':float(azimth_resolution),
        'Ground_range_resolution':float(range_resolution)/np.sin(theta_look),
        'coarse_line': coarse_line,
        'coarse_pixel': coarse_pixel,
        'Baseline orientation':alpha,
        'line_m': line_m,
        'pixel_m': pixel_m,
        'line_s': line_s,
        'pixel_s': pixel_s,
    }
    return result

def compute_orbitconv_from_velocities(sat_pos1,sat_pos2,vel1, vel2):
    #轨道收敛角度  两条相邻卫星轨道面之间的夹角
    norm_vec1 = np.cross(sat_pos1, vel1)
    norm_vec2 = np.cross(sat_pos2, vel2)
    # 归一化
    norm_vec1_unit = norm_vec1 / np.linalg.norm(norm_vec1)
    norm_vec2_unit = norm_vec2 / np.linalg.norm(norm_vec2)
    # 计算夹角
    cos_angle = np.dot(norm_vec1_unit, norm_vec2_unit)
    # 处理数值误差
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    orbitconv_rad = np.arccos(cos_angle)

    return orbitconv_rad

def compute_incidence_angle(sat_pos, ground_point):
    ##入射角是指雷达波束到达地面时与地表法线之间的夹角
    slant_vector = ground_point - sat_pos
    local_vertical = ground_point / np.linalg.norm(ground_point) #天空方向 地心指向地面点方向
    cos_incidence = np.dot(-slant_vector, local_vertical) / np.linalg.norm(slant_vector)
    incidence_angle = np.arccos(np.clip(cos_incidence, -1.0, 1.0)) * 180 / np.pi
    return incidence_angle


def print_baseline_report(result):
    print("=" * 70)
    usage()
    print("=" * 70)
    print(f"   B: {result['spatial_baseline']:.2f} m")
    print(f"   Bpar: {result['parallel_baseline']:.2f} m")
    print(f"   Bperp: {result['perpendicular_baseline']:.2f} m")
    print(f"   Bv: {result['vertical_baseline']:.2f} m")
    print(f"   Bh: {result['horizontal_baseline']:.2f} m")
    print(f"   theta: {result['theta_look']:.2f} °")
    print(f"   Baseline orientation:{result['Baseline orientation']:.2f}°")
    print(f"   inc: {result['incidence_angle']:.2f}°")
    print(f"   Height_amb: {result['height_ambiguity']:.2f} m")
    print(f"   Control point master (line,pixel,hei) = ({result['line_m']}, {result['pixel_m']}, 0)")
    print(f"   Control point slave (line,pixel,hei) = ({result['line_s']}, {result['pixel_s']}, 0)")
    print(f"   R: {result['slant_range']:.0f} m")
    print(f'   Critical_baseline: {result["Critical_baseline"]:.2f} m')
    print(f"   time delay: {result['time_difference']:.6f} s")
    print(f"   Slant_range_resolution:{result['Slant_range_resolution']:.2f} m")
    print(f"   Ground_range_resolution:{result['Ground_range_resolution']:.2f} m")
    print(f"   Azimth_range_resolution:{result['Azimth_range_resolution']:.2f} m")
    print(f"   Coarse_orbits_translation_lines: {result['coarse_line']:.0f} pixel")
    print(f"   Coarse_orbits_translation_pixels: {result['coarse_pixel']:.0f} pixel")
    print("=" * 70)

if __name__ == "__main__":
    RESFILE_MASTER = "master.res"
    RESFILE_SLAVE = "slave.res"
    try:
        center_lat = float(get_parameter('Scene_centre_latitude', RESFILE_MASTER, 1))
        center_lon = float(get_parameter('Scene_centre_longitude', RESFILE_MASTER, 1))
        ref_point = (center_lat, center_lon, 0.0) ##ECG model
    except:
        error('the code is error')
    result = compute_complete_baseline_analysis(RESFILE_MASTER, RESFILE_SLAVE, ref_point)
    print_baseline_report(result)

