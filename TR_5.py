import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

num_c = [1]
den_c = [1, 3, 2] 
sys_c = signal.TransferFunction(num_c, den_c)

Ts_values = [0.1, 0.5, 1.0]
T_sim_open = 10  
T_sim_closed = 15 
kp_fixed = 0.5    

def zamknij_petle_d(num_r, den_r, num_o, den_o, dt):
    num_open = np.convolve(num_r, num_o)
    den_open = np.convolve(den_r, den_o)
    
    max_len = max(len(num_open), len(den_open))
    num_open_pad = np.pad(num_open, (max_len - len(num_open), 0), 'constant')
    den_open_pad = np.pad(den_open, (max_len - len(den_open), 0), 'constant')
    
    den_closed = den_open_pad + num_open_pad
    return signal.TransferFunction(num_open, den_closed, dt=dt)

plt.figure(figsize=(10, 6))
t_c, y_c = signal.step(sys_c, T=np.linspace(0, T_sim_open, 1000))
plt.plot(t_c, y_c, 'k-', lw=2, label='Ciągły G(s)')

colors = ['tab:blue', 'tab:orange', 'tab:green']
sys_d_dict = {}

for Ts, color in zip(Ts_values, colors):
    sys_d = sys_c.to_discrete(dt=Ts, method='zoh')
    sys_d_dict[Ts] = sys_d 
    t_d, y_d = signal.dstep(sys_d, n=int(T_sim_open/Ts)+1)
    y_d = np.squeeze(y_d)
    plt.step(t_d, y_d, where='post', color=color, lw=2, alpha=0.8, label=f'Dyskretny ZOH (Ts = {Ts}s)')

plt.title('Wpływ dyskretyzacji na odpowiedź obiektu (Układ Otwarty)')
plt.xlabel('Czas [s]')
plt.ylabel('Wyjście y(t)')
plt.grid(True, ls='--')
plt.legend()
plt.show()

optymalne_ki = {}
historia_kosztow = {Ts: {'ki': [], 'Q': []} for Ts in Ts_values}

ki_kandydaci = np.linspace(0.01, 6.0, 300)

for Ts in Ts_values:
    sys_d = sys_d_dict[Ts]
    num_o = np.squeeze(sys_d.num)
    den_o = np.squeeze(sys_d.den)
    
    
    for ki in ki_kandydaci:
        num_r = [kp_fixed, ki * Ts - kp_fixed]
        den_r = [1, -1]
        sys_cl = zamknij_petle_d(num_r, den_r, num_o, den_o, dt=Ts)
        
        if np.any(np.abs(sys_cl.poles) >= 1.0):
            Q = 1e6 
        else:
            t_d, y_d = signal.dstep(sys_cl, n=int(T_sim_closed/Ts)+1)
            y_d = np.squeeze(y_d)
            e = 1.0 - y_d
            Q = np.sum(e**2) * Ts
            
        historia_kosztow[Ts]['ki'].append(ki)
        historia_kosztow[Ts]['Q'].append(Q)

    dane_ki = np.array(historia_kosztow[Ts]['ki'])
    dane_Q = np.array(historia_kosztow[Ts]['Q'])
    
    mask_stable = dane_Q < 100 
    if np.any(mask_stable):
        idx_min = np.argmin(dane_Q[mask_stable])
        optymalne_ki[Ts] = dane_ki[mask_stable][idx_min]
        min_Q = dane_Q[mask_stable][idx_min]


plt.figure(figsize=(10, 6))
for Ts, color in zip(Ts_values, colors):
    dane_ki = np.array(historia_kosztow[Ts]['ki'])
    dane_Q = np.array(historia_kosztow[Ts]['Q'])
    
    mask = dane_Q < 10 
    dane_ki_f = dane_ki[mask]
    dane_Q_f = dane_Q[mask]
    
    if len(dane_ki_f) > 0:
        plt.plot(dane_ki_f, dane_Q_f, color=color, lw=2, label=f'Krzywa kosztu (Ts = {Ts}s)')
    
        idx_min = np.argmin(dane_Q_f)
        plt.plot(dane_ki_f[idx_min], dane_Q_f[idx_min], marker='o', color='red', markersize=8, zorder=5)

plt.title(f'Funkcja kryterialna Q(ki) dla kp = {kp_fixed}')
plt.xlabel('Wzmocnienie całkujące (ki)')
plt.ylabel('Całkowita energia uchybu Q')
plt.ylim(bottom=0) 
plt.grid(True, ls='--')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))

num_r_c = [kp_fixed, optymalne_ki[0.1]] 
den_r_c = [1, 0]
num_open_c = np.convolve(num_r_c, num_c)
den_open_c = np.convolve(den_r_c, den_c)
sys_cl_c = signal.TransferFunction(num_open_c, np.polyadd(den_open_c, num_open_c))
t_cc, y_cc = signal.step(sys_cl_c, T=np.linspace(0, T_sim_closed, 1000))
plt.plot(t_cc, y_cc, 'k--', lw=2, label=f'Ref. Ciągły PI (ki={optymalne_ki[0.1]:.2f})')

for Ts, color in zip(Ts_values, colors):
    ki_opt = optymalne_ki[Ts]
    num_o = np.squeeze(sys_d_dict[Ts].num)
    den_o = np.squeeze(sys_d_dict[Ts].den)
    
    num_r = [kp_fixed, ki_opt * Ts - kp_fixed]
    den_r = [1, -1]
    sys_cl = zamknij_petle_d(num_r, den_r, num_o, den_o, dt=Ts)
    
    t_d, y_d = signal.dstep(sys_cl, n=int(T_sim_closed/Ts)+1)
    y_d = np.squeeze(y_d)
    
    plt.step(t_d, y_d, where='post', color=color, lw=2, alpha=0.8, 
             label=f'Optymalny dyskretny Ts={Ts}s (ki={ki_opt:.2f})')

plt.axhline(1.0, color='r', ls=':', alpha=0.7, label='Wartość zadana')
plt.title(f'Porównanie optymalnych systemów zamkniętych (kp = {kp_fixed})')
plt.xlabel('Czas [s]')
plt.ylabel('Wyjście y(t)')
plt.grid(True, ls='--')
plt.legend(loc='lower right')
plt.show()
