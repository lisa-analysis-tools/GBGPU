# the weights once after the loop over the terms: fewer numbers are alive inside it
import sys
p = sys.argv[1]; t = open(p).read()
def rep(a, b, n):
    global t
    assert t.count(a) == n, (t.count(a), a[:80]); t = t.replace(a, b)
rep('''    double pre_factor;
    cmplx weight_p, weight_c;
    get_polarization_weights(&weight_p, &weight_c, params);
''', '''    double pre_factor;
''', 2)
rep('''    cmplx tmp_channel_output[3];
    tmp_channel_output[0] = 0.0;
    tmp_channel_output[1] = 0.0;
    tmp_channel_output[2] = 0.0;
''', '''    cmplx sum_p[3], sum_c[3];
    for (int channel = 0; channel < 3; channel += 1)
    {
        sum_p[channel] = 0.0;
        sum_c[channel] = 0.0;
    }
''', 2)
rep('''        tmp_channel_output[channel] += sign * pre_factor * (xi_p * weight_p + xi_c * weight_c)
            * (get_strain(delay_em, params, bin_i) - get_strain(delay_rec, params, bin_i));
''', '''        cmplx term = sign * pre_factor * (get_strain(delay_em, params, bin_i) - get_strain(delay_rec, params, bin_i));
        sum_p[channel] += xi_p * term;
        sum_c[channel] += xi_c * term;
''', 2)
rep('''            tdi_channel[channel] = tmp_channel_output[channel];
''', '''            tdi_channel[channel] = weight_p * sum_p[channel] + weight_c * sum_c[channel];
''', 1)
rep('''        tdi_channel[channel] = tmp_channel_output[channel];
''', '''        tdi_channel[channel] = weight_p * sum_p[channel] + weight_c * sum_c[channel];
''', 1)
rep('''    if (is_okay)
    {
        for (int channel = 0; channel < 3; channel += 1)
''', '''    if (is_okay)
    {
        cmplx weight_p, weight_c;
        get_polarization_weights(&weight_p, &weight_c, params);
        for (int channel = 0; channel < 3; channel += 1)
''', 1)
rep('''    }
    for (int channel = 0; channel < 3; channel += 1)
    {
        tdi_channel[channel] = weight_p''', '''    }
    cmplx weight_p, weight_c;
    get_polarization_weights(&weight_p, &weight_c, params);
    for (int channel = 0; channel < 3; channel += 1)
    {
        tdi_channel[channel] = weight_p''', 1)
open(p, "w").write(t)
