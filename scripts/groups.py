"""Feature groups of APR-LHSQI v3, used in Table 5 and Figure 3 of the paper."""

GROUPS = {
    'Local statistics': [
        'S_mu', 'S_sigma', 'S_rho', 'S_gamma', 'S_kappa', 'LHSQI_rel_renorm', 'LHSQI_equal', 'QY_std', 'QY_q05',
        'QY_q10', 'QY_q25', 'Sm_s2', 'Ss_s2', 'Sr_s2', 'Sg_s2', 'Sk_s2', 'Sm_s4', 'Ss_s4', 'Sr_s4', 'Sg_s4', 'Sk_s4',
        'Sr_std', 'Sr_q05', 'Ss_std', 'Ss_q05', 'Q_worst10_blocks'],
    'Brightness and contrast': [
        'Y_mean_sim', 'Y_std_sim', 'mean_shift_sim', 'contrast_sim'],
    'Gradient and edges': [
        'grad_sim_mean', 'grad_stability', 'grad_q25', 'grad_q10', 'edge_grad_sim', 'detail_sim', 'block_sim',
        'grad_sim_scale2', 'grad_sim_scale4', 'orientation_sim_masked'],
    'Color': [
        'chroma_sim', 'sat_mean_sim', 'sat_std_sim', 'sat_sim', 'dE_mean', 'dE_q95', 'chroma_loss', 'chroma_gain'],
    'Existing metrics': [
        'MS_SSIM', 'FSIM_C', 'GMSD_s1', 'GMSD_s2', 'VIF_loss', 'VIF_gain'],
    'Frequency bands': [
        'band0_loss', 'band0_gain', 'band1_loss', 'band1_gain', 'band2_loss', 'band2_gain', 'band3_loss',
        'band3_gain', 'band4_loss', 'band4_gain', 'band5_loss', 'band5_gain'],
    'Pixel error': [
        'log_MSE', 'log_blockMSE_q99'],
    'Deep (VGG-16)': [
        'vgg1_texture', 'vgg1_structure', 'vgg1_l2', 'vgg1_l2_q95', 'vgg2_texture', 'vgg2_structure', 'vgg2_l2',
        'vgg2_l2_q95', 'vgg3_texture', 'vgg3_structure', 'vgg3_l2', 'vgg3_l2_q95', 'vgg4_texture', 'vgg4_structure',
        'vgg4_l2', 'vgg4_l2_q95', 'vgg5_texture', 'vgg5_structure', 'vgg5_l2', 'vgg5_l2_q95'],
}


def slug(group):
    return group.lower().replace(' ', '_')
