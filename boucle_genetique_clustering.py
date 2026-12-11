from collections import deque
import heapq
import random
import time

start_time = time.time()
print('Time start')

try:
    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    LOUVAIN_OK = True
except ImportError:
    LOUVAIN_OK = False

try:
    import numpy as np
    from sklearn.cluster import KMeans
    SPECTRAL_OK = True
except ImportError:
    SPECTRAL_OK = False

print(SPECTRAL_OK, LOUVAIN_OK)
print('Time import', time.time() - start_time)

# ------------------------------------------------------------------
# paramètres
# ------------------------------------------------------------------
# méthode de clustering initial : "louvain", "spectral", "melange" ou "kmedoids"
INIT_METHODE = "melange"
VALEURS_K = None             # None = k de 1 à nb_agents, ou une liste ex: [1, 2, 4]
RESOLUTIONS_LOUVAIN = (0.5, 1.0, 2.0)
FACTEUR_SIGMA = 0.3          # spectral : sigma = FACTEUR * médiane des distances

TAILLE_POPULATION = 40
NB_GENERATIONS = 150
NB_REDEMARRAGES = 4          # runs indépendants, on garde le meilleur
NB_ELITES = 2
TAILLE_TOURNOI = 3
MAX_MUTATIONS = 2            # nb max de mutations appliquées à un enfant
ESSAIS_MUTATION = 5         # essais pour obtenir une mutation applicable
PATIENCE = 50                # arrêt d'un run sans amélioration pendant N générations
EQUILIBRAGE_TOP = 3          # on choisit parmi les N noeuds dont le retrait gagne le plus
LS_ENFANTS = False            # 2-opt + or-opt complets sur les boucles modifiées
PENALITE_INACCESSIBLE = 1e6
TEMPS_MAX = 60             # limite de temps totale en secondes (None = aucune)
AFFICHER_PROGRES = True
SEED = None

POIDS_MUTATIONS = {
    "equilibrage": 0.35,     # déplace un noeud de la pire boucle vers une autre
    "deplacement": 0.20,     # déplace un segment de 1 à 3 noeuds vers une autre boucle
    "perturbation": 0.10,    # double-bridge dans une boucle, puis recherche locale
    "division": 0.15,        # coupe une boucle en deux
    "fusion": 0.20,          # recolle deux boucles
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

print("Time parameters", time.time() - start_time)


# ------------------------------------------------------------------
# dijkstra (calculé une seule fois)
# ------------------------------------------------------------------
def _dijkstra_tous(adj):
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
# boucles : longueur, 2-opt, or-opt
# ------------------------------------------------------------------
def _longueur(t, D):
    n = len(t)

    if n <= 1:
        return 0.0

    total = 0.0

    for i in range(n):
        d = D[t[i]][t[(i + 1) % n]]
        total += d if d != INF else PENALITE_INACCESSIBLE

    return total


def _meilleure_insertion(t, seg, D):
    """Meilleure position pour insérer seg (éventuellement retourné) dans le
    tour t. Retourne (surcoût, position, segment orienté). Insertion après pos."""
    n = len(t)
    a, b = seg[0], seg[-1]
    meilleur = (INF, 0, seg)

    for pos in range(n):
        x = t[pos]
        y = t[(pos + 1) % n]
        base = D[x][y]

        d = D[x][a] + D[b][y] - base

        if d < meilleur[0]:
            meilleur = (d, pos, seg)

        if len(seg) > 1:
            d = D[x][b] + D[a][y] - base

            if d < meilleur[0]:
                meilleur = (d, pos, seg[::-1])

    return meilleur


def _deux_opt(t, D):
    """2-opt complet, en place. Retourne True si le tour a changé."""
    n = len(t)

    if n < 4:
        return False

    change = False
    ameliore = True

    while ameliore:
        ameliore = False

        for i in range(n - 1):
            a = t[i]
            b = t[i + 1]

            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue

                c = t[j]
                d = t[(j + 1) % n]

                if D[a][c] + D[b][d] - D[a][b] - D[c][d] < -1e-9:
                    t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
                    ameliore = True
                    change = True
                    b = t[i + 1]

    return change


def _or_opt(t, D):
    """Or-opt complet (segments de 1 à 3 noeuds), en place."""
    n = len(t)

    if n < 5:
        return False

    change = False
    ameliore = True

    while ameliore:
        ameliore = False

        for L in (1, 2, 3):
            if n - L < 3:
                continue

            for i in range(n):
                seg = [t[(i + k) % n] for k in range(L)]
                p = t[i - 1]
                nx_ = t[(i + L) % n]
                gain = D[p][seg[0]] + D[seg[-1]][nx_] - D[p][nx_]

                if gain <= 1e-9:
                    continue

                reste = [t[(i + L + k) % n] for k in range(n - L)]
                delta, pos, s = _meilleure_insertion(reste, seg, D)

                if gain - delta > 1e-9:
                    t[:] = reste[:pos + 1] + s + reste[pos + 1:]
                    ameliore = True
                    change = True
                    break

            if ameliore:
                break

    return change


def _optimiser(t, D):
    """Recherche locale : 2-opt puis or-opt jusqu'à stabilité. Retourne une copie."""
    t = list(t)

    while True:
        c1 = _deux_opt(t, D)
        c2 = _or_opt(t, D)

        if not (c1 or c2):
            break

    return t


def _tour_nn(noeuds, D):
    restants = set(noeuds)
    courant = random.choice(noeuds)
    restants.remove(courant)
    tour = [courant]

    while restants:
        suivant = min(restants, key=lambda v: D[courant][v])
        tour.append(suivant)
        restants.remove(suivant)
        courant = suivant

    return tour


def _tour_groupe(groupe, D, cache):
    """Boucle optimisée d'un groupe de noeuds (mise en cache)."""
    cle = frozenset(groupe)
    t = cache.get(cle)

    if t is None:
        if len(groupe) == 1:
            t = tuple(groupe)
        else:
            t = tuple(_optimiser(_tour_nn(list(groupe), D), D))

        cache[cle] = t

    return list(t)


# ------------------------------------------------------------------
# individu = liste de boucles + longueurs (évaluation incrémentale)
# ------------------------------------------------------------------
def _repartir_agents(longueurs, nb_agents):
    """Au moins 1 agent par boucle, puis chaque agent supplémentaire va à la
    boucle dont l'idleness L/m est la plus grande (optimal pour un max)."""
    k = len(longueurs)
    m = [1] * k
    tas = [(-l, i) for i, l in enumerate(longueurs)]
    heapq.heapify(tas)

    for _ in range(nb_agents - k):
        _, i = heapq.heappop(tas)
        m[i] += 1
        heapq.heappush(tas, (-longueurs[i] / m[i], i))

    couts = [longueurs[i] / m[i] for i in range(k)]
    return m, couts


class _Ind:
    """Individu immuable : les boucles ne sont jamais modifiées en place."""
    __slots__ = ("boucles", "longueurs", "couts", "score")

    def __init__(self, boucles, longueurs, nb_agents):
        self.boucles = boucles
        self.longueurs = longueurs
        _, self.couts = _repartir_agents(longueurs, nb_agents)
        # (max, 2e max, ...) comparé lexicographiquement : évite les plateaux
        self.score = tuple(sorted(self.couts, reverse=True))


def _construire(ind, D, nb_agents, remplacer=None, supprimer=(), ajouter=()):
    """Nouvel individu : seules les boucles touchées sont recalculées."""
    remplacer = remplacer or {}
    boucles = []
    longueurs = []

    def traiter(b):
        b = _optimiser(b, D) if LS_ENFANTS else b
        return b, _longueur(b, D)

    for i, (b, l) in enumerate(zip(ind.boucles, ind.longueurs)):
        if i in supprimer:
            continue

        if i in remplacer:
            b, l = traiter(remplacer[i])

        boucles.append(b)
        longueurs.append(l)

    for b in ajouter:
        b, l = traiter(b)
        boucles.append(b)
        longueurs.append(l)

    if not boucles or len(boucles) > nb_agents or not all(boucles):
        return None

    return _Ind(boucles, longueurs, nb_agents)


def _individu_depuis_partition(groupes, D, nb_agents, cache):
    boucles = [_tour_groupe(g, D, cache) for g in groupes]
    longueurs = [_longueur(b, D) for b in boucles]
    return _Ind(boucles, longueurs, nb_agents)


def _memoriser(ind, run):
    if memoire["score"] is None or ind.score < memoire["score"]:
        memoire["score"] = ind.score
        memoire["boucles"] = [list(b) for b in ind.boucles]
        memoire["run"] = run


# ------------------------------------------------------------------
# clustering initial
# ------------------------------------------------------------------
def _centre(groupe, D):
    return min(groupe, key=lambda x: sum(D[x][y] for y in groupe))


def _kmedoids(noeuds, k, D, iterations=30):
    """k-medoids alterné, initialisation par points éloignés."""
    if k >= len(noeuds):
        return [[v] for v in noeuds]

    centres = [random.choice(noeuds)]

    while len(centres) < k:
        centres.append(max(
            (n for n in noeuds if n not in centres),
            key=lambda n: min(D[n][c] for c in centres)
        ))

    groupes = {}

    for _ in range(iterations):
        groupes = {c: [c] for c in centres}

        for n in noeuds:
            if n not in groupes:
                groupes[min(centres, key=lambda c: D[n][c])].append(n)

        nouveaux = [_centre(g, D) for g in groupes.values()]

        if set(nouveaux) == set(centres):
            break

        centres = nouveaux

    return list(groupes.values())


def _ajuster_k(groupes, k, D):
    """Fusionne les groupes les plus proches ou coupe le plus gros, jusqu'à k groupes."""
    groupes = [g for g in groupes if g]

    while len(groupes) > k:
        centres = [_centre(g, D) for g in groupes]
        meilleur = None

        for i in range(len(groupes)):
            for j in range(i + 1, len(groupes)):
                d = D[centres[i]][centres[j]]

                if meilleur is None or d < meilleur[0]:
                    meilleur = (d, i, j)

        _, i, j = meilleur
        groupes[i] = groupes[i] + groupes[j]
        del groupes[j]

    while len(groupes) < k:
        i = max(range(len(groupes)), key=lambda x: len(groupes[x]))
        g = groupes[i]

        if len(g) < 2:
            break

        parts = _kmedoids(g, 2, D)

        if len(parts) < 2:
            parts = [g[:len(g) // 2], g[len(g) // 2:]]

        groupes[i] = parts[0]
        groupes.extend(parts[1:])

    return groupes


def _bases_louvain(N, P):
    """Communautés Louvain pour plusieurs résolutions. Poids = 1/distance :
    une liaison courte est un lien fort."""
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for u in range(N):
        for v, w in P[u].items():
            G.add_edge(u, v, weight=1.0 / max(w, 1e-9))

    bases = []

    for r in RESOLUTIONS_LOUVAIN:
        comms = louvain_communities(
            G, weight="weight", resolution=r,
            seed=random.randrange(2 ** 31 - 1)
        )
        bases.append([sorted(c) for c in comms])

    return bases


def _preparer_spectral(D, N, kmax):
    """Vecteurs propres du Laplacien normalisé, calculés une seule fois."""
    Dn = np.array(D, dtype=float)
    fini = np.isfinite(Dn)
    grand = Dn[fini].max() if fini.any() else 1.0
    Dn[~fini] = 2 * max(grand, 1.0)

    hors_diag = Dn[~np.eye(N, dtype=bool)]

    if hors_diag.size == 0:
        return None

    sigma = FACTEUR_SIGMA * float(np.median(hors_diag))

    if sigma <= 0:
        sigma = 1.0

    A = np.exp(-Dn / sigma)
    np.fill_diagonal(A, 0.0)
    d = A.sum(axis=1)
    d[d <= 0] = 1e-12
    dm = 1.0 / np.sqrt(d)
    L = np.eye(N) - dm[:, None] * A * dm[None, :]
    _, vecs = np.linalg.eigh(L)

    return vecs[:, :kmax]


def _partition_spectrale(k, emb, N):
    try:
        X = emb[:, :k].copy()
        normes = np.linalg.norm(X, axis=1, keepdims=True)
        normes[normes == 0] = 1.0
        X /= normes
        labels = KMeans(
            n_clusters=k, n_init=5,
            random_state=random.randrange(2 ** 31 - 1)
        ).fit_predict(X)
    except Exception:
        return None

    groupes = {}

    for i, lab in enumerate(labels):
        groupes.setdefault(int(lab), []).append(i)

    return list(groupes.values())


def _methodes_actives():
    voulu = {
        "louvain": ["louvain"],
        "spectral": ["spectral"],
        "melange": ["louvain", "spectral"],
        "kmedoids": ["kmedoids"],
    }[INIT_METHODE]

    actives = []

    for m in voulu:
        if m == "louvain" and not LOUVAIN_OK:
            print("networkx absent : louvain remplace par k-medoids")
            m = "kmedoids"
        elif m == "spectral" and not SPECTRAL_OK:
            print("numpy/scikit-learn absents : spectral remplace par k-medoids")
            m = "kmedoids"

        if m not in actives:
            actives.append(m)

    return actives


def _partitions(N, P, D, nb_agents, methodes, emb):
    """Partitions candidates pour chaque k et chaque méthode (sans doublon)."""
    kmax = min(nb_agents, N)
    valeurs = VALEURS_K if VALEURS_K else range(1, kmax + 1)
    valeurs = [k for k in valeurs if 1 <= k <= kmax]
    bases = _bases_louvain(N, P) if "louvain" in methodes else None

    vus = set()
    resultat = []

    for k in valeurs:
        for m in methodes:
            if k == 1:
                groupes = [list(range(N))]
            elif m == "louvain":
                base = min(bases, key=lambda g: abs(len(g) - k))
                groupes = _ajuster_k([g[:] for g in base], k, D)
            elif m == "spectral":
                groupes = _partition_spectrale(k, emb, N)

                if groupes is None:
                    continue

                groupes = _ajuster_k(groupes, k, D)
            else:
                groupes = _ajuster_k(_kmedoids(list(range(N)), k, D), k, D)

            cle = frozenset(frozenset(g) for g in groupes)

            if cle in vus:
                continue

            vus.add(cle)
            resultat.append(groupes)

    return resultat


# ------------------------------------------------------------------
# mutations (toutes valides par construction grâce à Dijkstra)
# ------------------------------------------------------------------
def _muter(ind, D, nb_agents):
    """Retourne un nouvel individu, ou None si la mutation n'est pas applicable."""
    type_mut = random.choices(
        list(POIDS_MUTATIONS.keys()),
        weights=list(POIDS_MUTATIONS.values())
    )[0]

    k = len(ind.boucles)

    if type_mut == "equilibrage":
        # on décharge la boucle dont l'idleness est la pire
        if k < 2:
            return None

        w = max(range(k), key=ind.couts.__getitem__)
        t = ind.boucles[w]
        n = len(t)

        if n < 2:
            return None

        gains = sorted(
            (
                D[t[i - 1]][t[i]] + D[t[i]][t[(i + 1) % n]]
                - D[t[i - 1]][t[(i + 1) % n]],
                i
            )
            for i in range(n)
        )[::-1]

        i = random.choice(gains[:EQUILIBRAGE_TOP])[1]
        v = t[i]
        reste = t[:i] + t[i + 1:]

        options = []

        for u in range(k):
            if u != w:
                delta, pos, _ = _meilleure_insertion(ind.boucles[u], [v], D)
                options.append((delta, u, pos))

        options.sort()
        _, u, pos = random.choice(options[:2])
        cible = ind.boucles[u]
        nouvelle = cible[:pos + 1] + [v] + cible[pos + 1:]

        return _construire(ind, D, nb_agents, remplacer={w: reste, u: nouvelle})

    if type_mut == "deplacement":
        if k < 2:
            return None

        a, b = random.sample(range(k), 2)
        ta = ind.boucles[a]
        n = len(ta)

        if n < 2:
            return None

        longueur = random.randint(1, min(3, n - 1))
        i = random.randrange(n)
        ta = ta[i:] + ta[:i]
        seg = ta[:longueur]
        reste = ta[longueur:]

        tb = ind.boucles[b]
        _, pos, s = _meilleure_insertion(tb, seg, D)
        nouvelle = tb[:pos + 1] + s + tb[pos + 1:]

        return _construire(ind, D, nb_agents, remplacer={a: reste, b: nouvelle})

    if type_mut == "perturbation":
        i = random.randrange(k)
        t = ind.boucles[i]
        n = len(t)

        if n < 4:
            return None

        if n >= 8:
            # double-bridge : A B C D -> A C B D (la recherche locale ne le défait pas)
            p1, p2, p3 = sorted(random.sample(range(1, n), 3))
            nouvelle = t[:p1] + t[p2:p3] + t[p1:p2] + t[p3:]
        else:
            nouvelle = t[:]
            x, y = random.sample(range(n), 2)
            nouvelle[x], nouvelle[y] = nouvelle[y], nouvelle[x]

        return _construire(ind, D, nb_agents, remplacer={i: nouvelle})

    if type_mut == "division":
        if k >= nb_agents:
            return None

        i = random.randrange(k)
        t = ind.boucles[i]
        n = len(t)

        if n < 2:
            return None

        p = random.randrange(n)
        t = t[p:] + t[:p]
        q = random.randint(1, n - 1)

        return _construire(ind, D, nb_agents, remplacer={i: t[:q]}, ajouter=[t[q:]])

    if type_mut == "fusion":
        if k < 2:
            return None

        a, b = random.sample(range(k), 2)
        fusion = ind.boucles[a] + ind.boucles[b]

        return _construire(ind, D, nb_agents, remplacer={a: fusion}, supprimer={b})

    return None


def _enfant(parent, D, nb_agents):
    enfant = parent

    for _ in range(random.randint(1, MAX_MUTATIONS)):
        for _ in range(ESSAIS_MUTATION):
            resultat = _muter(enfant, D, nb_agents)

            if resultat is not None:
                enfant = resultat
                break

    return enfant


# ------------------------------------------------------------------
# un run : population initiale issue du clustering, puis évolution
# ------------------------------------------------------------------
def _evolution(N, P, D, nb_agents, run, t_fin, methodes, emb, cache):
    print("Time start evolution", time.time() - start_time)
    partitions = _partitions(N, P, D, nb_agents, methodes, emb)
    population = [
        _individu_depuis_partition(g, D, nb_agents, cache)
        for g in partitions
    ]
    population.sort(key=lambda i: i.score)
    population = population[:TAILLE_POPULATION]

    score_init = population[0].score
    _memoriser(population[0], run)

    # on complète la population avec des variantes des meilleurs départs
    while len(population) < TAILLE_POPULATION:
        parent = random.choice(population[:max(1, len(population) // 2)])
        population.append(_enfant(parent, D, nb_agents))

    meilleur_local = None
    sans_amelioration = 0

    for generation in range(NB_GENERATIONS):
        time_gen = time.time()
        print("Time start generation",generation, time_gen - start_time)

        population.sort(key=lambda i: i.score)
        tete = population[0]

        if meilleur_local is None or tete.score < meilleur_local:
            meilleur_local = tete.score
            sans_amelioration = 0
            _memoriser(tete, run)
        else:
            sans_amelioration += 1

        if AFFICHER_PROGRES and generation % 10 == 0:
            print(
                f"[run {run}] gen {generation} | "
                f"idleness max = {tete.score[0]:.2f} | "
                f"{len(tete.boucles)} boucle(s)"
            )

        if sans_amelioration >= PATIENCE:
            break

        if t_fin is not None and time.time() > t_fin:
            break

        nouvelle = population[:NB_ELITES]

        i = 0
        while len(nouvelle) < TAILLE_POPULATION:
            i = i+1
            
            candidats = random.sample(
                population, min(TAILLE_TOURNOI, len(population))
            )
            parent = min(candidats, key=lambda i: i.score)
            #nouvelle.append(_enfant(parent, D, nb_agents))
            enfant = parent
            
            for _ in range(random.randint(1, MAX_MUTATIONS)):
                for _ in range(ESSAIS_MUTATION):
                    resultat = _muter(enfant, D, nb_agents)
        
                    if resultat is not None:
                        enfant = resultat
                        break
            nouvelle.append(enfant)

        print("Time end generation", generation, time.time() - time_gen)
        population = nouvelle

    _memoriser(min(population, key=lambda i: i.score), run)
    print("Time end evolution", time.time() - start_time)
    return score_init


# ------------------------------------------------------------------
# initialisation
# ------------------------------------------------------------------
def initialisation(agents):
    print("Time start initialisation", time.time() - start_time)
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

    # 2. poids des liaisons P[u][v] (première liaison vers v, comme choisir_destination)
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

    # 4. clustering initial + algo génétique avec redémarrages
    methodes = _methodes_actives()
    emb = None

    if "spectral" in methodes:
        emb = _preparer_spectral(D, N, min(nb_agents, N))

        if emb is None:
            methodes = [m for m in methodes if m != "spectral"] or ["kmedoids"]

    cache = {}
    t_fin = time.time() + TEMPS_MAX if TEMPS_MAX is not None else None
    meilleur_init = None

    for run in range(NB_REDEMARRAGES):
        s = _evolution(N, P, D, nb_agents, run, t_fin, methodes, emb, cache)

        if meilleur_init is None or s < meilleur_init:
            meilleur_init = s

        if t_fin is not None and time.time() > t_fin:
            break

    boucles = memoire["boucles"]

    if boucles is None:
        print("erreur : aucune solution trouvee")
        initialise = True
        return

    if sorted(i for b in boucles for i in b) != list(range(N)):
        print("erreur : certains noeuds ne sont pas couverts par les boucles")

    longueurs = [_longueur(b, D) for b in boucles]
    repartition, couts = _repartir_agents(longueurs, nb_agents)

    print(
        f"[patrouille] methode={INIT_METHODE} | "
        f"idleness max apres clustering = {meilleur_init[0]:.2f} | "
        f"finale = {max(couts):.2f} (run {memoire['run']}) | "
        f"{len(boucles)} boucle(s) | "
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

        for i in range(len(circuit) - 1):
            if not any(l.cible == circuit[i + 1] for l in circuit[i].liaisons):
                print(
                    f"erreur circuit : "
                    f"{circuit[i].id} -> {circuit[i + 1].id} "
                    f"pas une liaison valide"
                )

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

    print("Time end initialisation", time.time() - start_time)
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
