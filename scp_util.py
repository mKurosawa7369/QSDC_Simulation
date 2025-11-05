import random
basis_states = ["0", "1", "+", "-"]
def set_scp_states(m):
    states = []
    for _ in range(m):
        states.append(random.choice(basis_states))
    return states

def set_scp_pos(n, m):
    scp_pos = random.sample(range(3*n+m), m)
    scp_pos.sort()
    photon_pos = [i for i in range(3*n+m) if i not in scp_pos]
    return (scp_pos, photon_pos)

def initialize_scp(qc, qr, states):
    for i, state in enumerate(states):
        if state == "1":
            qc.x(qr[i])
        elif state == "+":
            qc.h(qr[i])
        elif state == "-":
            qc.x(qr[i])
            qc.h(qr[i])
        else:
            pass