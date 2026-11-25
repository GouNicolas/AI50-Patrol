from collections import deque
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
PATIENCE = 120                # arrêt d'un run sans amélioration pendant N générations
BRUIT_INIT = 0.1             # proba de choisir un voisin au hasard dans la marche initiale
PORTEE_ECHANGE = 3           # écart max (en positions) entre 2 noeuds échangés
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
# évaluation
# ------------------------------------------------------------------
def _info_boucle(b, P):
    """
    Retourne (longueur, multi).
    multi vaut None si un noeud n'est visité qu'une fois par la boucle : dans ce
    cas l'idleness de la boucle avec m agents est exactement L / m.
    Sinon (tous les noeuds visités plusieurs fois) multi contient les positions
    cumulées de chaque noeud, pour calculer l'écart réel.
    """
    n = len(b)

    if n == 1:
        return (0.0, None)

    cumul = 0.0
    positions = {}

    for i, x in enumerate(b):
        positions.setdefault(x, []).append(cumul)
        cumul += P[x][b[(i + 1) % n]]

    if any(len(v) == 1 for v in positions.values()):
        return (cumul, None)

    return (cumul, list(positions.values()))


def _cout_boucle(info, m):
    """Idleness max d'une boucle parcourue par m agents espacés régulièrement."""
    longueur, multi = info
    s = longueur / m

    if multi is None or s <= 0:
        return s

    pire = 0.0

    for visites in multi:
        # on replie les passages modulo l'espacement entre agents
        f = sorted(p % s for p in visites)
        ecart = f[0] + s - f[-1]

        for k in range(len(f) - 1):
            ecart = max(ecart, f[k + 1] - f[k])

        pire = max(pire, ecart)

    return pire


def _repartir_agents(infos, nb_agents):
    """
    Au moins 1 agent par boucle, puis chaque agent supplémentaire va à la
    boucle dont l'idleness est la plus grande (optimal pour minimiser un max).
    Retourne (agents par boucle, coût de chaque boucle).
    """
    k = len(infos)
    m = [1] * k
    couts = [_cout_boucle(infos[i], 1) for i in range(k)]

    for _ in range(nb_agents - k):
        i = max(range(k), key=couts.__getitem__)
        m[i] += 1
        couts[i] = _cout_boucle(infos[i], m[i])

    return m, couts


def _evaluer(individu, P, nb_agents):
    """
    Score = coûts des boucles triés par ordre décroissant (comparaison
    lexicographique) : on minimise d'abord le max, puis le 2e max, etc.
    Ça évite les plateaux d'un simple max.
    """
    infos = [_info_boucle(b, P) for b in individu]
    _, couts = _repartir_agents(infos, nb_agents)
    return tuple(sorted(couts, reverse=True))


# ------------------------------------------------------------------
# validité
# ------------------------------------------------------------------
def _valide(individu, P, nb_agents):
    """Chaque boucle doit être une marche fermée réelle. La couverture de tous
    les noeuds est conservée par construction par toutes les mutations."""
    if not individu or len(individu) > nb_agents:
        return False

    for b in individu:
        n = len(b)

        if n == 0:
            return False

        if n >= 2:
            for i in range(n):
                if b[(i + 1) % n] not in P[b[i]]:
                    return False

    return True


# ------------------------------------------------------------------
# marche initiale (plus proche voisin sur le graphe)
# ------------------------------------------------------------------
def _bfs(source, P, est_cible):
    """Plus court chemin (en nombre de liaisons) vers le premier noeud accepté."""
    prec = {source: None}
    file = deque([source])

    while file:
        u = file.popleft()

        for v in P[u]:
            if v not in prec:
                prec[v] = u

                if est_cible(v):
                    chemin = [v]

                    while prec[chemin[-1]] is not None:
                        chemin.append(prec[chemin[-1]])

                    return chemin[::-1]

                file.append(v)

    return None


def _marche_initiale(N, P):
    """Marche fermée couvrant tous les noeuds : voisin non visité le plus proche,
    avec un peu de hasard. En cul-de-sac, on revient par BFS vers un noeud libre."""
    depart = random.randrange(N)
    visite = {depart}
    marche = [depart]
    courant = depart

    while len(visite) < N:
        libres = [v for v in P[courant] if v not in visite]

        if libres:
            if random.random() < BRUIT_INIT:
                suivant = random.choice(libres)
            else:
                suivant = min(libres, key=P[courant].get)

            chemin = [courant, suivant]
        else:
            chemin = _bfs(courant, P, lambda v: v not in visite)

            if chemin is None:
                break

        marche.extend(chemin[1:])
        visite.update(chemin)
        courant = chemin[-1]

    if courant != depart:
        retour = _bfs(courant, P, lambda v: v == depart)

        if retour is not None:
            marche.extend(retour[1:-1])

    return marche


# ------------------------------------------------------------------
# mutations (uniquement des mouvements réels sur le graphe)
# ------------------------------------------------------------------
def _muter(individu, P, nb_agents):
    """Retourne un nouvel individu valide, ou None si la mutation a échoué."""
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

        if a[i] == a[j]:
            return None

        a[i], a[j] = a[j], a[i]

    elif type_mut == "inversion":
        a = random.choice(nouveau)
        n = len(a)

        if n < 3:
            return None

        i = random.randrange(n)
        prec = a[i - 1]

        # on ne garde que les fins de segment dont les 2 nouvelles liaisons existent
        candidats = [
            j for j in range(i + 1, n)
            if a[j] in P[prec] and a[(j + 1) % n] in P[a[i]]
        ]

        if not candidats:
            return None

        j = random.choice(candidats)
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
        reste = a[longueur:]

        # la boucle restante doit rester fermée
        if len(reste) >= 2 and reste[0] not in P[reste[-1]]:
            return None

        nouveau[ia] = reste
        candidats = []

        for w, b in enumerate(nouveau):
            nb = len(b)

            for k in range(nb):
                x = b[k]
                y = b[(k + 1) % nb]

                # on exclut la remise à la place d'origine
                if (
                    seg[0] in P[x] and y in P[seg[-1]]
                    and not (w == ia and k == nb - 1)
                ):
                    candidats.append((w, k, False))

                if longueur > 1 and seg[-1] in P[x] and y in P[seg[0]]:
                    candidats.append((w, k, True))

        if not candidats:
            return None

        w, k, inverse = random.choice(candidats)
        nouveau[w][k + 1:k + 1] = seg[::-1] if inverse else seg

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

        # deux arcs a[:q] et a[q:], chacun doit pouvoir se refermer
        candidats = [
            q for q in range(1, n)
            if (q == 1 or a[0] in P[a[q - 1]])
            and (q == n - 1 or a[q] in P[a[-1]])
        ]

        if not candidats:
            return None

        q = random.choice(candidats)
        nouveau[ia] = a[:q]
        nouveau.append(a[q:])

    elif type_mut == "fusion":
        if len(nouveau) < 2:
            return None

        ia, ib = random.sample(range(len(nouveau)), 2)
        a = nouveau[ia]
        b = nouveau[ib]
        i = random.randrange(len(a))
        suiv = a[(i + 1) % len(a)]

        # on insère b (entrée en j) entre a[i] et son suivant
        candidats = [
            j for j in range(len(b))
            if b[j] in P[a[i]] and suiv in P[b[j - 1]]
        ]

        if not candidats:
            return None

        j = random.choice(candidats)
        nouveau[ia] = a[:i + 1] + b[j:] + b[:j] + a[i + 1:]
        del nouveau[ib]

    return nouveau if _valide(nouveau, P, nb_agents) else None


# ------------------------------------------------------------------
# un run de l'algo génétique
# ------------------------------------------------------------------
def _evolution(N, P, nb_agents, run, t_fin):
    population = []

    for _ in range(TAILLE_POPULATION):
        marche = _marche_initiale(N, P)

        if len(set(marche)) == N and _valide([marche], P, nb_agents):
            population.append([marche])

    if not population:
        return False

    scores = [_evaluer(ind, P, nb_agents) for ind in population]
    meilleur_local = None
    sans_amelioration = 0

    for generation in range(NB_GENERATIONS):
        ordre = sorted(range(len(population)), key=scores.__getitem__)
        tete = ordre[0]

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

        while len(nouvelle_pop) < TAILLE_POPULATION:
            candidats = random.sample(
                range(len(population)),
                min(TAILLE_TOURNOI, len(population))
            )
            parent = min(candidats, key=scores.__getitem__)
            enfant = [b[:] for b in population[parent]]

            for _ in range(random.randint(1, MAX_MUTATIONS)):
                for _ in range(ESSAIS_MUTATION):
                    resultat = _muter(enfant, P, nb_agents)

                    if resultat is not None:
                        enfant = resultat
                        break

            nouvelle_pop.append(enfant)
            nouveaux_scores.append(_evaluer(enfant, P, nb_agents))

        population = nouvelle_pop
        scores = nouveaux_scores

    # dernière génération
    k = min(range(len(population)), key=scores.__getitem__)
    _memoriser(population[k], scores[k], run)
    return True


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

    # 3. algo génétique avec redémarrages, la mémoire garde le meilleur
    t_fin = time.time() + TEMPS_MAX if TEMPS_MAX is not None else None

    for run in range(NB_REDEMARRAGES):
        _evolution(N, P, nb_agents, run, t_fin)

        if t_fin is not None and time.time() > t_fin:
            break

    boucles = memoire["boucles"]

    if boucles is None:
        print(
            "erreur : aucune marche fermée valide trouvée "
            "(graphe non fortement connexe ?)"
        )
        initialise = True
        return

    infos = [_info_boucle(b, P) for b in boucles]
    repartition, couts = _repartir_agents(infos, nb_agents)

    print(
        f"[patrouille] idleness max estimee = {max(couts):.2f} "
        f"(run {memoire['run']}) | {len(boucles)} boucle(s) | "
        f"longueurs = {[round(i[0], 1) for i in infos]} | "
        f"agents = {repartition}"
    )

    # 4. placement régulier des agents sur chaque boucle
    liste_agents = list(agents)
    pos_agent = 0

    for i_boucle, b in enumerate(boucles):
        n = len(b)

        # circuit fermé : le premier noeud est répété à la fin
        if n == 1:
            circuit = [noeuds[b[0]]]
            cumul = [0.0]
            longueur = 0.0
        else:
            circuit = [noeuds[i] for i in b] + [noeuds[b[0]]]
            cumul = [0.0]

            for k in range(n):
                cumul.append(cumul[-1] + P[b[k]][b[(k + 1) % n]])

            longueur = cumul[-1]

        m = repartition[i_boucle]

        for j in range(m):
            agent = liste_agents[pos_agent]
            pos_agent += 1

            if n == 1:
                p, idx = 0, 0
            else:
                cible = j * longueur / m
                p = min(range(n), key=lambda k: abs(cumul[k] - cible))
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

        for i in b:
            clusters_noeuds.setdefault(noeuds[i], i_boucle)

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
