# %%
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.result import marginal_counts
import random
import numpy as np
from make_first_electron_entanglement import make_first_electron_entanglement
from make_second_electron_entanglement import make_second_electron_entanglement

# %%
N = 6 # メッセージの長さ
n = 30 # 準備する電子-光子ペアの数(3n)
m = 100 # scp(セキュリティチェック光子)の個数
all_photon_length = 3*n + m
if n <= N:
    raise ValueError("n must be greater than N")
photon_loss_prob = 0.05
# send_message = np.random.randint(0, 2, size=N)
send_message = [1,0,1,1,0,1]
print(N, n, m, all_photon_length, send_message)

# %% [markdown]
# ## Circuit 1
# 1つ目の遠隔電子エンタングルペアを生成

# %%
surviving_electron_states_1 = make_first_electron_entanglement(N, n, m, photon_loss_prob)

# %% [markdown]
# $\Psi$:Psi, $\Phi$:Phi

# %%
surviving_electron_states_2 = make_second_electron_entanglement(N, n, m, photon_loss_prob)

# %% [markdown]
# # Circuit 3
# 2つの遠隔電子エンタングルペアをもとに原子を操作し、メッセージをやり取りする

# %%
# 原子
alice_atom = QuantumRegister(3*N, name='alice_atom')
bob_atom = QuantumRegister(3*N, name='bob_atom')
# 残った遠隔電子エンタングルペア1
alice_electron_1_final = QuantumRegister(3*N, name='ae1_final')
bob_electron_1_final = QuantumRegister(3*N, name='be1_final')
# 残った遠隔電子エンタングルペア2
alice_electron_2_final = QuantumRegister(3*N, name='ae2_final')
bob_electron_2_final = QuantumRegister(3*N, name='be2_final')
# 電子測定用古典ビット1
alice_electron_measure_1 = ClassicalRegister(3*N, name='aem1')
bob_electron_measure_groups = [ClassicalRegister(3, name=f'bemg1{i}') for i in range(N)]
# 電子測定用古典ビット2
alice_electron_measure_2 = ClassicalRegister(3*N, name='aem2')
bob_electron_measure_2 = ClassicalRegister(3*N, name='bem2')
circuit_3 = QuantumCircuit(
    alice_atom,
    bob_atom,
    alice_electron_1_final,
    bob_electron_1_final,
    alice_electron_2_final,
    bob_electron_2_final,
    alice_electron_measure_1,
    alice_electron_measure_2,
    bob_electron_measure_2,
    )
for group in bob_electron_measure_groups:
    circuit_3.add_register(group)

# %% [markdown]
# 手動で遠隔電子エンタングルペアを初期化

# %%
print(surviving_electron_states_1)
print(surviving_electron_states_2)

# %%
for i in range(3*N):
    state = surviving_electron_states_1[i]
    # ベル状態を手動で準備
    circuit_3.h(alice_electron_1_final[i])
    circuit_3.cx(alice_electron_1_final[i], bob_electron_1_final[i])
    if state == 'Psi+': # |01> + |10>
        circuit_3.x(bob_electron_1_final[i])
    elif state == 'Psi-': # |01> - |10>
        circuit_3.z(alice_electron_1_final[i])
        circuit_3.x(bob_electron_1_final[i])

# %%
for i in range(3*N):
    state = surviving_electron_states_2[i]
    # ベル状態を手動で準備
    circuit_3.h(alice_electron_2_final[i])
    circuit_3.cx(alice_electron_2_final[i], bob_electron_2_final[i])
    if state == 'Psi+': # |01> + |10>
        circuit_3.x(bob_electron_2_final[i])
    elif state == 'Psi-': # |01> - |10>
        circuit_3.z(alice_electron_2_final[i])
        circuit_3.x(bob_electron_2_final[i])
    elif state == 'Phi': # |00> - |11>
        # ここではプロトコルが機能するように、
        # BSM結果 'Phi' は |Phi+> 状態に対応すると仮定する
        pass

# %% [markdown]
# Aliceの原子を初期化

# %% [markdown]
# 1ビット目を$|+\rangle$に(Step 1)

# %%
for i in range(N):
    circuit_3.h(alice_atom[i*3])

# %% [markdown]
# 各グループで、1ビット目を制御ビット、2,3ビット目をターゲットビットとしてCNOT適用(Step 3)

# %%
for i in range(N):
    circuit_3.cx(alice_atom[i*3], alice_atom[i*3 + 1])
    circuit_3.cx(alice_atom[i*3], alice_atom[i*3 + 2])

# %% [markdown]
# CNOTを適用(Aliceは原子を制御、電子をターゲット、Bobはその逆)

# %%
for i in range(3*N):
    circuit_3.cx(alice_atom[i], alice_electron_1_final[i])
    circuit_3.cx(bob_electron_1_final[i], bob_atom[i])

# %% [markdown]
# Aliceは電子をZ基底で測定

# %%
circuit_3.measure(alice_electron_1_final, alice_electron_measure_1)

# %% [markdown]
# Bobは電子をX基底で測定

# %%
circuit_3.h(bob_electron_1_final)
for i in range(N):
    qubit_slice = bob_electron_1_final[3*i : 3*(i+1)]
    clbit_register = bob_electron_measure_groups[i]
    circuit_3.measure(qubit_slice, clbit_register)

# %% [markdown]
# 各原子グループに対して、対応するAliceの電子の測定結果に
# 
# 0が含まれる -> Bobの原子には何もしない
# 
# 測定結果が1 -> Bobの対応する原子に$\sigma_x$

# %%
for i in range(3*N):
    with circuit_3.if_test((alice_electron_measure_1[i], 1)):
        circuit_3.x(bob_atom[i])

# %% [markdown]
# 各原子グループに対して、対応するBobの電子の測定結果に
# 
# -(1)が偶数個 -> Aliceの原子には何もしない
# 
# -(1)が奇数個 -> Aliceの対応する原子に$\sigma_z$

# %%
for i in range(N):
    group_register = bob_electron_measure_groups[i]
    with circuit_3.if_test((group_register, 4)):
        circuit_3.z(alice_atom[3*i])
    with circuit_3.if_test((group_register, 2)):
        circuit_3.z(alice_atom[3*i+1])
    with circuit_3.if_test((group_register, 1)):
        circuit_3.z(alice_atom[3*i+2])
    with circuit_3.if_test((group_register, 7)):
        circuit_3.z(alice_atom[3*i : 3*(i+1)])

# %%
# for i in range(N):
#     group_register = bob_electron_measure_groups[i]
#     with circuit_3.if_test((group_register, 4)):
#         circuit_3.z(alice_atom[3*i : 3*(i+1)])
#     with circuit_3.if_test((group_register, 2)):
#         circuit_3.z(alice_atom[3*i : 3*(i+1)])
#     with circuit_3.if_test((group_register, 1)):
#         circuit_3.z(alice_atom[3*i : 3*(i+1)])
#     with circuit_3.if_test((group_register, 7)):
#         circuit_3.z(alice_atom[3*i : 3*(i+1)])

# %% [markdown]
# 送信メッセージが1なら、Bobは自分の原子グループに$U_1$(ビット反転)を適用

# %%
for i in range(N):
    if send_message[i] == 1:
        circuit_3.x(bob_atom[3*i])
        circuit_3.x(bob_atom[3*i+1])
        circuit_3.x(bob_atom[3*i+2])

# %% [markdown]
# 原子の状態を電子の状態に転写

# %%
for i in range(3*N):
    circuit_3.cx(alice_atom[i], alice_electron_2_final[i])
    circuit_3.cx(bob_electron_2_final[i], bob_atom[i])

# %% [markdown]
# ### Step 9

# %% [markdown]
# AliceとBobは$Z_e$基底でそれぞれの電子状態を測定する

# %%
# circuit_3.h(bob_electron_2_final)

circuit_3.measure(alice_electron_2_final, alice_electron_measure_2)
circuit_3.measure(bob_electron_2_final, bob_electron_measure_2)

# %% [markdown]
# 補足資料に従うと、Aliceは$Z_e$基底で、Bobは$X_e$基底でそれぞれの電子状態を測定する

# %%
simulator = AerSimulator()
job = simulator.run(circuit_3, shots=1)
result = job.result()
counts = result.get_counts(circuit_3)

# %%
alice_indices = [circuit_3.clbits.index(bit) for bit in alice_electron_measure_2]
alice_counts = marginal_counts(counts, alice_indices)
alice_electron_measure_result = list(alice_counts.keys())[0][::-1]
bob_indices = [circuit_3.clbits.index(bit) for bit in bob_electron_measure_2]
bob_counts = marginal_counts(counts, bob_indices)
bob_electron_measure_result = list(bob_counts.keys())[0][::-1]

# %% [markdown]
# ![image.png](attachment:image.png)

# %%
encoded_message = []
for i in range(3*N):
    if surviving_electron_states_2[i] in ['Psi+', 'Psi-']:
        if alice_electron_measure_result[i] == bob_electron_measure_result[i]:
            encoded_message.append(1)
        else:
            encoded_message.append(0)
    else:
        if alice_electron_measure_result[i] == bob_electron_measure_result[i]:
            encoded_message.append(0)
        else:
            encoded_message.append(1)

# %%
encoded_message

# %%
planetext = []
for i in range(N):
    if sum(encoded_message[3*i:3*(i+1)]) >= 2:
        planetext.append(1)
    else:
        planetext.append(0)

# %%
send_message, planetext

# %% [markdown]
# 


