from collections import deque
import heapq
import random

# ------------------------------------------------------------------
# paramètres de l'algo génétique
# ------------------------------------------------------------------
TAILLE_POPULATION = 100
NB_GENERATIONS = 400
NB_ELITES = 2
TAILLE_TOURNOI = 3
MAX_MUTATIONS = 3            # nb max de mutations appliquées à un enfant
PATIENCE = 300               # arrêt si aucune amélioration pendant N générations
PROBA_DIVISION = 0.2         # proba qu'un segment déplacé crée une nouvelle boucle
POIDS_MUTATIONS = {
    "echange": 0.35,
    "segment": 0.2,
    "inversion": 0.20,
    "fusion": 0.10,
}
PENALITE_INACCESSIBLE = 1e6  # coût d'un saut entre 2 noeuds non reliés
SEED = 42                  # mettre un entier pour des résultats reproductibles

INF = float("inf")

# circuit de patrouille par id d'agent
circuits_agents = {}
objectifs_agents = {}

# lien noeud -> indice de boucle
clusters_noeuds = {}

initialise = False


# ------------------------------------------------------------------
# outils
# ------------------------------------------------------------------
def _dijkstra_tous(adj):
    """Plus courts chemins entre toutes les paires de noeuds (indices)."""
    n = len(adj)
    dist = []
    prec = []

    for source in range(n):
        d = [INF] * n
        p = [None] * n
        d[source] = 0.0
        tas = [(0.0, source)]

        while tas:
            cout, u = heapq.heappop(tas)

            if cout > d[u]:
                continue

            for v, poids in adj[u]:
                nc = cout + poids

                if nc < d[v]:
                    d[v] = nc
                    p[v] = u
                    heapq.heappush(tas, (nc, v))

        dist.append(d)
        prec.append(p)

    return dist, prec


def _longueur_boucle(boucle, D):
    n = len(boucle)

    if n <= 1:
        return 0.0

    total = 0.0

    for i in range(n):
        d = D[boucle[i]][boucle[(i + 1) % n]]
        total += d if d != INF else PENALITE_INACCESSIBLE

    return total


def _repartir_agents(longueurs, tailles, nb_agents):
    """
    Répartit nb_agents entre les boucles (au moins 1 chacune) pour minimiser
    sum(n_i * L_i / (2 * m_i)). La fonction est convexe en m_i, donc le
    glouton (on donne le prochain agent à la boucle qui gagne le plus) est optimal.
    """
    nb = len(longueurs)
    m = [1] * nb

    def gain(i):
        return tailles[i] * longueurs[i] / 2 * (1 / m[i] - 1 / (m[i] + 1))

    tas = [(-gain(i), i) for i in range(nb)]
    heapq.heapify(tas)

    for _ in range(nb_agents - nb):
        _, i = heapq.heappop(tas)
        m[i] += 1
        heapq.heappush(tas, (-gain(i), i))

    return m


def _evaluer(individu, D, nb_agents, nb_noeuds):
    longueurs = [_longueur_boucle(b, D) for b in individu]
    tailles = [len(b) for b in individu]
    m = _repartir_agents(longueurs, tailles, nb_agents)

    cout = sum(
        tailles[i] * longueurs[i] / (2 * m[i])
        for i in range(len(individu))
    )

    return cout / nb_noeuds


# ------------------------------------------------------------------
# mutations
# ------------------------------------------------------------------
def _muter(individu, nb_agents):
    """Applique une mutation (en place) sur une liste de boucles."""
    type_mut = random.choices(
        list(POIDS_MUTATIONS.keys()),
        weights=list(POIDS_MUTATIONS.values())
    )[0]

    if type_mut == "echange":
        a = random.choice(individu)
        b = random.choice(individu)
        i = random.randrange(len(a))
        j = random.randrange(len(b))
        a[i], b[j] = b[j], a[i]

    elif type_mut == "segment":
        a = random.choice(individu)
        i = random.randrange(len(a))
        j = random.randrange(i, len(a))
        segment = a[i:j + 1]
        del a[i:j + 1]

        if len(individu) < nb_agents and random.random() < PROBA_DIVISION:
            individu.append(segment)          # division : nouvelle boucle
        else:
            b = random.choice(individu)
            pos = random.randint(0, len(b))
            b[pos:pos] = segment

        individu[:] = [b for b in individu if b]

    elif type_mut == "inversion":
        a = random.choice(individu)

        if len(a) >= 3:
            i = random.randrange(len(a) - 1)
            j = random.randrange(i + 1, len(a))
            a[i:j + 1] = reversed(a[i:j + 1])

    elif type_mut == "fusion":
        if len(individu) > 1:
            i, j = random.sample(range(len(individu)), 2)
            b = individu[j]
            pos = random.randint(0, len(individu[i]))
            individu[i][pos:pos] = b
            del individu[j]


def _algo_genetique(nb_noeuds, D, nb_agents):
    """Retourne (meilleur individu, coût). Individu = liste de boucles d'indices."""

    def individu_aleatoire():
        perm = list(range(nb_noeuds))
        random.shuffle(perm)
        return [perm]                     # on commence avec une seule boucle

    population = [individu_aleatoire() for _ in range(TAILLE_POPULATION)]
    scores = [_evaluer(i, D, nb_agents, nb_noeuds) for i in population]

    meilleur = None
    meilleur_score = INF
    sans_amelioration = 0

    for generation in range(NB_GENERATIONS):
        ordre = sorted(range(len(population)), key=lambda k: scores[k])

        if scores[ordre[0]] < meilleur_score - 1e-9:
            meilleur_score = scores[ordre[0]]
            meilleur = [b[:] for b in population[ordre[0]]]
            sans_amelioration = 0
        else:
            sans_amelioration += 1

        if sans_amelioration >= PATIENCE:
            break

        # élites conservées telles quelles
        nouvelle_pop = [[b[:] for b in population[k]] for k in ordre[:NB_ELITES]]
        nouveaux_scores = [scores[k] for k in ordre[:NB_ELITES]]

        while len(nouvelle_pop) < TAILLE_POPULATION:
            # sélection par tournoi
            candidats = random.sample(
                range(len(population)),
                min(TAILLE_TOURNOI, len(population))
            )
            parent = min(candidats, key=lambda k: scores[k])

            enfant = [b[:] for b in population[parent]]

            for _ in range(random.randint(1, MAX_MUTATIONS)):
                _muter(enfant, nb_agents)

            nouvelle_pop.append(enfant)
            nouveaux_scores.append(_evaluer(enfant, D, nb_agents, nb_noeuds))

        population = nouvelle_pop
        scores = nouveaux_scores

    # dernière génération
    k = min(range(len(population)), key=lambda k: scores[k])

    if scores[k] < meilleur_score:
        meilleur_score = scores[k]
        meilleur = [b[:] for b in population[k]]

    return meilleur, meilleur_score


# ------------------------------------------------------------------
# initialisation
# ------------------------------------------------------------------
def initialisation(agents):
    global circuits_agents, objectifs_agents
    global clusters_noeuds, initialise

    circuits_agents = {}
    objectifs_agents = {}
    clusters_noeuds = {}
    initialise = False

    if SEED is not None:
        random.seed(SEED)

    if not agents:
        return

    # 1. récupération de tous les noeuds accessibles depuis les agents
    tous_noeuds = set()
    file = deque(
        a.noeud_actuel for a in agents
        if a.noeud_actuel is not None
    )

    while file:
        noeud = file.popleft()

        if noeud in tous_noeuds:
            continue

        tous_noeuds.add(noeud)

        for l in noeud.liaisons:
            if l.cible not in tous_noeuds:
                file.append(l.cible)

    noeuds = list(tous_noeuds)

    if not noeuds:
        return

    if len(agents) > len(noeuds):
        print("attention : plus d'agent que de noeud")

    index = {n: i for i, n in enumerate(noeuds)}
    nb_noeuds = len(noeuds)
    nb_agents = len(agents)

    # 2. plus courts chemins entre toutes les paires de noeuds
    adj = [
        [(index[l.cible], l.poids) for l in n.liaisons if l.cible in index]
        for n in noeuds
    ]
    D, precedent = _dijkstra_tous(adj)

    # 3. algo génétique : on cherche les boucles
    boucles, cout = _algo_genetique(nb_noeuds, D, nb_agents)

    longueurs = [_longueur_boucle(b, D) for b in boucles]
    tailles = [len(b) for b in boucles]
    repartition = _repartir_agents(longueurs, tailles, nb_agents)

    print(
        f"[patrouille] idleness estimee = {cout:.2f} | "
        f"{len(boucles)} boucle(s) | longueurs = "
        f"{[round(x, 1) for x in longueurs]} | agents = {repartition}"
    )

    # 4. reconstruction des vrais circuits (liste de noeuds consécutifs reliés)
    def chemin_reel(o, a):
        chemin = [a]
        courant = a

        while courant != o:
            courant = precedent[o][courant]

            if courant is None:
                return [o, a]      # inaccessible (sera signalé plus bas)

            chemin.append(courant)

        chemin.reverse()
        return chemin

    def developper(boucle):
        if len(boucle) == 1:
            return [noeuds[boucle[0]]]

        parcours = [boucle[0]]

        for i in range(len(boucle)):
            o = boucle[i]
            a = boucle[(i + 1) % len(boucle)]
            parcours.extend(chemin_reel(o, a)[1:])

        return [noeuds[i] for i in parcours]

    def poids_liaison(a, b):
        return min(l.poids for l in a.liaisons if l.cible == b)

    # 5. placement régulier des agents sur chaque boucle
    liste_agents = list(agents)
    pos_agent = 0

    for i_boucle, boucle in enumerate(boucles):
        circuit = developper(boucle)

        # vérification de la validité du circuit
        for i in range(len(circuit) - 1):
            if not any(l.cible == circuit[i + 1] for l in circuit[i].liaisons):
                print(
                    f"erreur circuit : "
                    f"{circuit[i].id} -> {circuit[i + 1].id} "
                    f"pas une liaison valide"
                )

        # distance cumulée le long du circuit
        cumul = [0.0]

        for i in range(len(circuit) - 1):
            try:
                cumul.append(cumul[-1] + poids_liaison(circuit[i], circuit[i + 1]))
            except ValueError:
                cumul.append(cumul[-1])

        longueur = cumul[-1]
        m = repartition[i_boucle]

        for j in range(m):
            agent = liste_agents[pos_agent]
            pos_agent += 1

            if len(circuit) < 2:
                p, idx = 0, 0
            else:
                cible = j * longueur / m
                p = min(
                    range(len(circuit) - 1),
                    key=lambda k: abs(cumul[k] - cible)
                )
                idx = p + 1

            circuits_agents[agent.id] = circuit
            objectifs_agents[agent.id] = idx

            # tp à la position espacée sur la boucle
            noeud = circuit[p]
            agent.noeud_actuel = noeud
            agent.x = noeud.x
            agent.y = noeud.y
            agent.destination = None
            agent.noeud_depart_trajet = noeud
            agent.temps_trajet_total = 0.0
            agent.temps_trajet_ecoule = 0.0

        for i in boucle:
            clusters_noeuds[noeuds[i]] = i_boucle

    initialise = True

def choisir_destination(agent, agents, TEMPS_SIMULATION):
    global initialise

    if not initialise:
        initialisation(agents)

    if agent.destination is not None:
        return

    noeud_actuel = agent.noeud_actuel

    if noeud_actuel is None:
        return

    circuit = circuits_agents.get(agent.id, [])

    if len(circuit) < 2:
        return

    idx = objectifs_agents.get(agent.id, 1)

    if idx >= len(circuit):
        idx = 1

    # si l'agent est arrive a sa cible, passer a l'etape suivante
    if noeud_actuel == circuit[idx]:
        idx = (idx + 1) % len(circuit)

        if idx == 0:
            idx = 1

    # si l'index ne correspond pas a la position reelle, chercher la prochaine occurrence
    elif circuit[idx - 1] != noeud_actuel:
        positions = [
            i for i, noeud in enumerate(circuit)
            if noeud == noeud_actuel and i > 0
        ]

        if positions:
            idx = (positions[0] + 1) % len(circuit)

            if idx == 0:
                idx = 1

    cible = circuit[idx]

    # verif si cible accessible direct
    liaison_trouvee = next(
        (l for l in noeud_actuel.liaisons if l.cible == cible),
        None
    )

    if liaison_trouvee is None:
        print(
            f"[debug] agent={agent.id} | "
            f"pos={agent.noeud_actuel.id if agent.noeud_actuel else None} | "
            f"debut_circuit={circuit[0].id if circuit else None}"
        )

        print(
            f"agent {agent.id} bloque : "
            f"pos={noeud_actuel.id}, "
            f"cible={cible.id}, idx={idx}"
        )

        circuit = circuits_agents.get(agent.id, [])
        print("circuit :", [n.id for n in circuit])
        print("position actuelle :", agent.noeud_actuel.id)
        print("cible demandee :", cible.id)

        return

    objectifs_agents[agent.id] = idx

    agent.destination = cible
    agent.noeud_depart_trajet = noeud_actuel
    agent.temps_trajet_total = (
        liaison_trouvee.poids / agent.vitesse
        if agent.vitesse > 0
        else float("inf")
    )
    agent.temps_trajet_ecoule = 0.0
