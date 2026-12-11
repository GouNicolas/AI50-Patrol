from collections import deque
import heapq
import random
import time

# ------------------------------------------------------------------
# paramètres de l'algo génétique
# ------------------------------------------------------------------
TAILLE_POPULATION = 100
NB_GENERATIONS = 400
NB_REDEMARRAGES = 5          # runs indépendants, on garde le meilleur
NB_ELITES = 2
TAILLE_TOURNOI = 3
MAX_MUTATIONS = 2            # nb max de mutations appliquées à un enfant
ESSAIS_MUTATION = 10         # essais pour obtenir une mutation valide
PATIENCE = 120               # arrêt d'un run sans amélioration pendant N générations
BRUIT_INIT = 0.1             # proba de ne pas prendre le plus proche voisin à l'init
PORTEE_ECHANGE = 3           # écart max (en positions) entre 2 noeuds échangés
PENALITE_INACCESSIBLE = 1e6  # coût d'un saut entre 2 noeuds non reliés
TEMPS_MAX = None             # limite de temps totale en secondes (None = aucune)
AFFICHER_PROGRES = False
SEED = None                  # un entier pour des résultats reproductibles

POIDS_MUTATIONS = {
    "echange": 0.25,         # échange de 2 noeuds proches dans une boucle
    "inversion": 0.25,       # 2-opt : inversion d'un segment
    "deplacement": 0.20,     # déplacement d'un segment de 1 à 3 noeuds (or-opt)
    "division": 0.20,        # coupe une boucle en deux
    "fusion": 0.10,          # recolle deux boucles
}

INF = float("inf")

# circuit de patrouille par id d'agent
circuits_agents = {}
objectifs_agents = {}

# lien noeud -> indice de boucle
clusters_noeuds = {}

# mémoire de la meilleure configuration trouvée (tous runs confondus)
memoire = {"score": None, "boucles": None, "run": None}

initialise = False


# ------------------------------------------------------------------
# mémoire de la meilleure config
# ------------------------------------------------------------------
def _memoriser(individu, score, run):
    """Sauvegarde l'individu s'il bat le meilleur score connu."""
    if memoire["score"] is None or score < memoire["score"]:
        memoire["score"] = score
        memoire["boucles"] = [b[:] for b in individu]
        memoire["run"] = run
        return True

    return False


# ------------------------------------------------------------------
# dijkstra (calculé une seule fois)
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


# ------------------------------------------------------------------
# évaluation
# ------------------------------------------------------------------
def _longueur_boucle(b, D):
    n = len(b)

    if n <= 1:
        return 0.0

    total = 0.0

    for i in range(n):
        d = D[b[i]][b[(i + 1) % n]]
        total += d if d != INF else PENALITE_INACCESSIBLE

    return total


def _repartir_agents(longueurs, nb_agents):
    """
    Au moins 1 agent par boucle, puis chaque agent supplémentaire va à la
    boucle dont l'idleness (L / m) est la plus grande : optimal pour minimiser
    un max. Retourne (agents par boucle, coût de chaque boucle).
    """
    k = len(longueurs)
    m = [1] * k
    couts = list(longueurs)

    for _ in range(nb_agents - k):
        i = max(range(k), key=couts.__getitem__)
        m[i] += 1
        couts[i] = longueurs[i] / m[i]

    return m, couts


def _evaluer(individu, D, nb_agents):
    """
    Score = coûts des boucles triés par ordre décroissant (comparaison
    lexicographique) : on minimise d'abord le max, puis le 2e max, etc.
    Ça évite les plateaux d'un simple max.
    """
    longueurs = [_longueur_boucle(b, D) for b in individu]
    _, couts = _repartir_agents(longueurs, nb_agents)
    return tuple(sorted(couts, reverse=True))


def _valide(individu, nb_agents):
    """Avec Dijkstra toute permutation est réalisable : on vérifie seulement
    le nombre de boucles et l'absence de boucle vide."""
    return 0 < len(individu) <= nb_agents and all(individu)


# ------------------------------------------------------------------
# tour initial (plus proche voisin, avec un peu de hasard)
# ------------------------------------------------------------------
def _tour_initial(N, D):
    courant = random.randrange(N)
    restants = set(range(N))
    restants.remove(courant)
    tour = [courant]

    while restants:
        classes = sorted(restants, key=lambda v: D[courant][v])

        if len(classes) > 1 and random.random() < BRUIT_INIT:
            suivant = random.choice(classes[:3])
        else:
            suivant = classes[0]

        tour.append(suivant)
        restants.remove(suivant)
        courant = suivant

    return tour


# ------------------------------------------------------------------
# mutations
# ------------------------------------------------------------------
def _muter(individu, nb_agents):
    """Retourne un nouvel individu, ou None si la mutation n'a pas pu s'appliquer."""
    type_mut = random.choices(
        list(POIDS_MUTATIONS.keys()),
        weights=list(POIDS_MUTATIONS.values())
    )[0]

    nouveau = [b[:] for b in individu]

    if type_mut == "echange":
        a = random.choice(nouveau)
        n = len(a)

        if n < 2:
            return None

        i = random.randrange(n)
        j = (i + random.randint(1, min(PORTEE_ECHANGE, n - 1))) % n
        a[i], a[j] = a[j], a[i]

    elif type_mut == "inversion":
        a = random.choice(nouveau)
        n = len(a)

        if n < 3:
            return None

        i = random.randrange(n - 1)
        j = random.randrange(i + 1, n)
        a[i:j + 1] = a[i:j + 1][::-1]

    elif type_mut == "deplacement":
        ia = random.randrange(len(nouveau))
        a = nouveau[ia]
        n = len(a)

        if n < 2:
            return None

        longueur = random.randint(1, min(3, n - 1))
        i = random.randrange(n)
        a = a[i:] + a[:i]
        seg = a[:longueur]
        nouveau[ia] = a[longueur:]

        w = random.randrange(len(nouveau))
        pos = random.randint(0, len(nouveau[w]))

        if random.random() < 0.5:
            seg = seg[::-1]

        nouveau[w][pos:pos] = seg

    elif type_mut == "division":
        if len(nouveau) >= nb_agents:
            return None

        ia = random.randrange(len(nouveau))
        a = nouveau[ia]
        n = len(a)

        if n < 2:
            return None

        p = random.randrange(n)
        a = a[p:] + a[:p]
        q = random.randint(1, n - 1)
        nouveau[ia] = a[:q]
        nouveau.append(a[q:])

    elif type_mut == "fusion":
        if len(nouveau) < 2:
            return None

        ia, ib = random.sample(range(len(nouveau)), 2)
        a = nouveau[ia]
        b = nouveau[ib]
        i = random.randint(0, len(a))
        j = random.randrange(len(b))
        a[i:i] = b[j:] + b[:j]
        del nouveau[ib]

    return nouveau if _valide(nouveau, nb_agents) else None


# ------------------------------------------------------------------
# un run de l'algo génétique
# ------------------------------------------------------------------
def _evolution(N, D, nb_agents, run, t_fin):
    population = [[_tour_initial(N, D)] for _ in range(TAILLE_POPULATION)]
    scores = [_evaluer(ind, D, nb_agents) for ind in population]
    meilleur_local = None
    sans_amelioration = 0
    historique_idleness = []

    for generation in range(NB_GENERATIONS):
        time_gen = time.time()
        print("Time start generation", generation, time_gen)
        ordre = sorted(range(len(population)), key=scores.__getitem__)
        tete = ordre[0]
        historique_idleness.append(scores[tete][0])

        if meilleur_local is None or scores[tete] < meilleur_local:
            meilleur_local = scores[tete]
            sans_amelioration = 0
            _memoriser(population[tete], scores[tete], run)
        else:
            sans_amelioration += 1

        if AFFICHER_PROGRES and generation % 50 == 0:
            print(
                f"[run {run}] gen {generation} | "
                f"idleness max = {scores[tete][0]:.2f} | "
                f"{len(population[tete])} boucle(s)"
            )

        if sans_amelioration >= PATIENCE:
            break

        if t_fin is not None and time.time() > t_fin:
            break

        # élites conservées telles quelles
        nouvelle_pop = [[b[:] for b in population[k]] for k in ordre[:NB_ELITES]]
        nouveaux_scores = [scores[k] for k in ordre[:NB_ELITES]]

        print("Time while", generation, time.time() - time_gen)
        while len(nouvelle_pop) < TAILLE_POPULATION:
            # sélection par tournoi
            candidats = random.sample(
                range(len(population)),
                min(TAILLE_TOURNOI, len(population))
            )
            parent = min(candidats, key=scores.__getitem__)
            enfant = [b[:] for b in population[parent]]

            for _ in range(random.randint(1, MAX_MUTATIONS)):
                for _ in range(ESSAIS_MUTATION):
                    resultat = _muter(enfant, nb_agents)

                    if resultat is not None:
                        enfant = resultat
                        break

            nouvelle_pop.append(enfant)
            nouveaux_scores.append(_evaluer(enfant, D, nb_agents))
            print("Time end generation", generation, time.time() - time_gen)

        population = nouvelle_pop
        scores = nouveaux_scores
    else:
        # La boucle a aussi produit la génération suivant la dernière itération.
        historique_idleness.append(min(scores)[0])

    # dernière génération
    k = min(range(len(population)), key=scores.__getitem__)
    _memoriser(population[k], scores[k], run)
    return historique_idleness


def _afficher_historique_idleness(historiques):
    import matplotlib.pyplot as plt

    for run, historique in enumerate(historiques):
        plt.plot(
            range(len(historique)),
            historique,
            label=f"Run {run}"
        )

    plt.title("Evolution de l'idleness maximale estimee")
    plt.xlabel("Generation")
    plt.ylabel("Idleness maximale estimee")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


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

    memoire["score"] = None
    memoire["boucles"] = None
    memoire["run"] = None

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
    N = len(noeuds)
    nb_agents = len(agents)

    # 2. poids des liaisons : P[u][v]. On prend la première liaison vers v,
    # comme le fait choisir_destination, pour rester cohérent.
    P = []

    for n in noeuds:
        d = {}

        for l in n.liaisons:
            v = index.get(l.cible)

            if v is not None and l.cible is not n and v not in d:
                d[v] = l.poids

        P.append(d)

    # 3. plus courts chemins entre toutes les paires de noeuds
    adj = [list(d.items()) for d in P]
    D, precedent = _dijkstra_tous(adj)

    # 4. algo génétique avec redémarrages, la mémoire garde le meilleur
    t_fin = time.time() + TEMPS_MAX if TEMPS_MAX is not None else None
    historiques_idleness = []

    for run in range(NB_REDEMARRAGES):
        if AFFICHER_PROGRES:
            historiques_idleness.append(
                _evolution(N, D, nb_agents, run, t_fin)
            )
        else:
            _evolution(N, D, nb_agents, run, t_fin)

        if t_fin is not None and time.time() > t_fin:
            break

    if AFFICHER_PROGRES:
        _afficher_historique_idleness(historiques_idleness)

    boucles = memoire["boucles"]

    if boucles is None:
        print("erreur : aucune solution trouvee")
        initialise = True
        return

    longueurs = [_longueur_boucle(b, D) for b in boucles]
    repartition, couts = _repartir_agents(longueurs, nb_agents)

    print(
        f"[patrouille] idleness max estimee = {max(couts):.2f} "
        f"(run {memoire['run']}) | {len(boucles)} boucle(s) | "
        f"longueurs = {[round(x, 1) for x in longueurs]} | "
        f"agents = {repartition}"
    )

    # 5. reconstruction des vrais circuits (liste de noeuds consécutifs reliés)
    def chemin_reel(o, a):
        chemin = [a]
        courant = a

        while courant != o:
            courant = precedent[o][courant]

            if courant is None:
                return [o, a]      # inaccessible (signalé plus bas)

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

    # 6. placement régulier des agents sur chaque boucle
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
            w = P[index[circuit[i]]].get(index[circuit[i + 1]])
            cumul.append(cumul[-1] + (w if w is not None else 0.0))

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
