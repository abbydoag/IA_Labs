import random
import copy
import time

def random_state():
    return [random.randint(0,7) for _ in range(8)]

def atacking_num(state):
    attack = 0
    for i in range(8): #-
        for j in range(i+1, 8): #|
            #=fila o diagonal
            if state[i] == state[j] or abs(state[i]-state[j]) == abs(i-j):
                attack += 1
    return attack

def solution(state):
    return atacking_num(state) == 0

#Hill climbing
def hill_climbing(state_init=None, iteraciones=1000):
    if state_init is None:
        current_state = random_state()
    else:
        current_state = copy.copy(state_init)

    steps = 0

    for _ in range (iteraciones):
        current_attacks = atacking_num(current_state)

        #si solucion
        if current_attacks == 0:
            return current_state, steps, current_attacks
        
        #vecinos
        best_neighbor = None
        best_atacks = current_attacks

        for column in range(8):
            og_row = current_state[column]

            for new_row in range(8):
                if new_row != og_row:
                    #nevo vecino
                    neighbor = copy.copy(current_state)
                    neighbor[column] = new_row
                    
                    neighbor_attacks = atacking_num(neighbor)
                    
                    if neighbor_attacks < best_atacks:
                        best_atacks = neighbor_attacks
                        best_neighbor = neighbor
        
        #estanco
        if best_neighbor is None or best_atacks >= current_attacks:
            return current_state, steps, current_attacks
        
        #mejor vecino mover
        current_state = best_neighbor
        steps += 1
    
    return current_state, steps, atacking_num(current_state)


def hill_climbing_restart(restarts=10, iteraciones=1000):
    best_state = None
    best_attacks = float('inf')
    total_steps = 0
    current_restarts = 0

    for restart in range(restarts):
        state, steps, attacks = hill_climbing(None, iteraciones)
        total_steps += steps
        current_restarts += 1

        if attacks < best_attacks:
            best_attacks = attacks
            best_state = state

        if attacks == 0:
            return best_state, total_steps, best_attacks, current_restarts
        
    return best_state, total_steps, best_attacks, restarts

def beam_search(k=3, iteraciones=100):
    # k = no. estados que hay en cada nivel
    beam = [random_state() for _ in range(k)]
    steps = 0

    for _ in range(iteraciones):
        #revisar para solcuioin 
        for state in beam:
            if atacking_num(state) == 0:
                return state, steps, 0
    #vecinos que se hacen
    neighbors = []

    for state in beam:
        for column in range(8):
            og_row = state[column]

            for new_row in range(8):
                if new_row != og_row:
                    neighbor = copy.copy(state)
                    neighbor[column] = new_row
                    attacks = atacking_num(neighbor)
                    neighbors.append((attacks, neighbor))
    #ordenar no. de ataques
    neighbors.sort(key=lambda x:x[0])

    #k-best
    new_beam = []
    checked = set()

    for attacks, state in neighbors:
        state_tuple = tuple(state)
        if state_tuple not in checked:
            checked.add(state_tuple)
            new_beam.append(state)
            if len(new_beam) == k:
                break
    
    #estanco
    if not new_beam or new_beam == beam:
        best_state = min(beam, key=atacking_num)
        return best_state, steps, atacking_num(best_state)
    
    beam = new_beam
    steps += 1

    best_state = min(beam, key=atacking_num)
    return best_state, steps, atacking_num(best_state)

def execute_diferent_values(algoritmo, name, iteraciones=1000, **kwargs):
    success = 0
    largo_episodio = []
    heuristics = []
    times = []

    for _ in range(iteraciones):
        start = time.time()

        if name == 'Hill Climbing':
            state, steps, attacks = algoritmo()
        elif name == 'Hill Climbing Restart':
            state, steps, attacks, restarts = algoritmo(
                restarts=kwargs.get('restarts', 10),
                iteraciones=kwargs.get('iteraciones', 1000)
            )
        elif name == 'Beam Search':
            state, steps, attacks = algoritmo(
                k=kwargs.get('k', 3),
                iteraciones=kwargs.get('iteraciones', 100)
            )

        finish = time.time()

        if attacks == 0:
            success += 1
        
        largo_episodio.append(steps)
        heuristics.append(attacks)
        times.append(finish-start)

    results = {
        'Algoritmo': name,
        'Param': kwargs,
        'Exito': (success/iteraciones)*100,
        'Largo episodio prom': sum(largo_episodio)/iteraciones,
        'Valor heuristico prom': sum(heuristics)/iteraciones,
        'Tiempo segundos prom': sum(times)/iteraciones 
    }
    
    print(f"\n{name} {kwargs if kwargs else ''}")
    print(f"- Exito (%): {results['Exito']:.2f}%")
    print(f"- Pasos promedio: {results['Largo episodio prom']:.2f}")
    print(f"- Ataques promedio: {results['Valor heuristico prom']:.2f}")
    print(f"- Tiempo promedio: {results['Tiempo segundos prom']:.4f}s")

    return results

if __name__ == "__main__":
    print("░"*70)
    print("PROBLEMA DE LAS 8 REINAS, BUSQUEDA LOCAL")
    print("░"*70)

    results = []

    #Hill climibng
    print("-"*50)
    print(".... Hill Climbing ....")
    results.append(execute_diferent_values(
        hill_climbing,
        'Hill Climbing',
        iteraciones=1000
    ))
    #Hill Climbing Restart
    print("-"*60)
    print(".... Hill Climbing Restart ....")
    results.append(execute_diferent_values(
        hill_climbing_restart,
        'Hill Climbing Restart',
        iteraciones=1000,
        restarts=10
    ))
    #Beam search
    print("-"*50)
    print(".... Beam Search ....")
    for k  in [2, 5, 10]:
        print(f"-Beam Search (k={k}):")
        results.append(execute_diferent_values(
            beam_search,
            'Beam Search',
            iteraciones=1000,
            k=k
        ))

    print("="*80)
    print(f"{'Algoritmo':<25} {'Exito (%)':<10} {'Pasos':<12} {'Ataques':<10} {'Tiempo (s)':<10}")
    print("-"*80)

    for r in results:
        nombre = r['Algoritmo']
        if r['Param']:
            if 'k' in r['Param']:
                nombre = f"Beam Search (k={r['Param']['k']})"
            elif 'restarts' in r['Param']:
                nombre = "Hill Climbing Reinicio"
        
        print(f"{nombre:<25} {r['Exito']:<10.2f} {r['Largo episodio prom']:<12.2f} {r['Valor heuristico prom']:<10.2f} {r['Tiempo segundos prom']:<10.4f}")
