import heapq
import itertools
import os
from collections import deque

# =====================================================================
# Choix de l'algo de clustering : "bfs" | "kmedoids" | "louvain"
# Si None, il est deduit du nom du fichier (ex: algo_louvain.py ->
# louvain), ce qui permet de copier ce fichier 3 fois pour le benchmark
# sans rien modifier dedans. Par defaut : kmedoids.
# =====================================================================

AFFICHER_CLUSTERS = False  # True pour afficher la taille des clusters

# circuit de patrouille par id d'agent
circuits_agents = {}
objectifs_agents = {}

# lien noeud -> numero de cluster
clusters_noeuds = {}

# agents pour lesquels l'initialisation a ete faite
_agents_init = []


# =====================================================================
# OUTILS GRAPHE
# =====================================================================

def composantes_depuis_agents(agents):
    """Renvoie [(noeuds_de_la_composante, [agents dedans]), ...].

    On ne garde que les noeuds accessibles depuis un agent.
    """
    composantes = []
    index = {}  # noeud -> numero de composante

    for agent in agents:
        depart = agent.noeud_actuel

        if depart is None:
            continue

        if depart not in index:
            numero = len(composantes)
            noeuds = []
            index[depart] = numero
            file = deque([depart])

            while file:
                noeud = file.popleft()
                noeuds.append(noeud)

                for l in noeud.liaisons:
                    if l.cible not in index:
                        index[l.cible] = numero
                        file.append(l.cible)

            composantes.append((noeuds, []))

        composantes[index[depart]][1].append(agent)

    return composantes


def plus_courts_chemins(noeuds):
    """Dijkstra depuis chaque noeud, sur tout le graphe (pas seulement
    sur un cluster : un agent peut traverser la zone d'un autre).

    dist[a][b] = cout du plus court chemin, prec[a][b] = predecesseur de
    b sur le chemin qui part de a.
    """
    dist = {}
    prec = {}
    compteur = itertools.count()

    for origine in noeuds:
        d = {origine: 0.0}
        p = {}
        file = [(0.0, next(compteur), origine)]

        while file:
            cout, _, noeud = heapq.heappop(file)

            if cout > d[noeud]:
                continue

            for l in noeud.liaisons:
                nouveau_cout = cout + l.poids

                if nouveau_cout < d.get(l.cible, float("inf")):
                    d[l.cible] = nouveau_cout
                    p[l.cible] = noeud
                    heapq.heappush(
                        file,
                        (nouveau_cout, next(compteur), l.cible)
                    )

        dist[origine] = d
        prec[origine] = p

    return dist, prec


def chemin(prec, origine, arrivee):
    resultat = [arrivee]
    courant = arrivee

    while courant != origine:
        courant = prec[origine][courant]
        resultat.append(courant)

    resultat.reverse()
    return resultat


# =====================================================================
# CLUSTERING 2 : k-medoids sur les plus courts chemins du graphe
# =====================================================================

def clusteriser_kmedoids(noeuds, k, dist, depart=None):
    noeuds = sorted(noeuds, key=lambda n: n.id)

    if k >= len(noeuds):
        return [{n} for n in noeuds]

    # init deterministe : le noeud le plus central, puis le plus eloigne
    # de tous les medoides deja choisis
    premier = min(
        noeuds,
        key=lambda n: (sum(dist[n][m] for m in noeuds), n.id)
    )
    medoides = [premier]

    while len(medoides) < k:
        suivant = max(
            (n for n in noeuds if n not in medoides),
            key=lambda n: (min(dist[n][m] for m in medoides), -n.id)
        )
        medoides.append(suivant)

    groupes = []

    for _ in range(100):
        # affectation au medoide le plus proche
        groupes = [set() for _ in medoides]

        for n in noeuds:
            i = min(
                range(len(medoides)),
                key=lambda j: (dist[n][medoides[j]], j)
            )
            groupes[i].add(n)

        # nouveau medoide = membre qui minimise la somme des distances
        nouveaux = [
            min(
                sorted(g, key=lambda n: n.id),
                key=lambda c: sum(dist[c][m] for m in g)
            )
            for g in groupes
        ]

        if nouveaux == medoides:
            break

        medoides = nouveaux

    return groupes



# =====================================================================
# CIRCUIT D'UN CLUSTER (commun aux 3 algos)
# =====================================================================

def construire_cycle(groupe, dist, prec):
    """Cycle de patrouille qui passe par tous les noeuds du groupe
    (plus proche voisin + 2-opt), developpe en vrai chemin sur le graphe.

    Renvoie le cycle ouvert : le retour vers le premier noeud est
    implicite.
    """
    membres = sorted(groupe, key=lambda n: n.id)

    if len(membres) == 1:
        return [membres[0]]

    depart = membres[0]
    non_visites = set(membres)
    non_visites.remove(depart)
    tour = [depart]
    courant = depart

    while non_visites:
        suivant = min(
            non_visites,
            key=lambda n: (dist[courant][n], n.id)
        )
        tour.append(suivant)
        non_visites.remove(suivant)
        courant = suivant

    # 2-opt
    amelioration = True

    while amelioration:
        amelioration = False
        n = len(tour)

        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a = tour[i - 1]
                b = tour[i]
                c = tour[j]
                d = tour[(j + 1) % n]

                ancien = dist[a][b] + dist[c][d]
                nouveau = dist[a][c] + dist[b][d]

                if nouveau < ancien - 1e-9:
                    tour[i:j + 1] = reversed(tour[i:j + 1])
                    amelioration = True

    # reconstruction du parcours reel
    parcours = [tour[0]]

    for i in range(len(tour)):
        origine = tour[i]
        arrivee = tour[(i + 1) % len(tour)]
        parcours.extend(chemin(prec, origine, arrivee)[1:])

    return parcours[:-1]


# =====================================================================
# INITIALISATION GENERIQUE
# =====================================================================

def initialisation(agents):
    global circuits_agents, objectifs_agents
    global clusters_noeuds, _agents_init

    circuits_agents = {}
    objectifs_agents = {}
    clusters_noeuds = {}
    _agents_init = list(agents)

    if not agents:
        return
    
    numero_global = 0

    # une composante connexe a la fois (chaque agent reste dans la sienne)
    for noeuds, agents_comp in composantes_depuis_agents(agents):
        dist, prec = plus_courts_chemins(noeuds)

        k = min(len(agents_comp), len(noeuds))

        if len(agents_comp) > len(noeuds):
            print("attention : plus d'agent que de noeud")

        # 1. clustering (seule etape qui change selon l'algo)
        groupes = clusteriser_kmedoids(
            noeuds, k, dist, agents_comp[0].noeud_actuel
        )

        if AFFICHER_CLUSTERS:
            print(
                "clusteriser_kmedoids : tailles des clusters :",
                sorted(len(g) for g in groupes)
            )

        # 2. un cycle par cluster
        cycles = [construire_cycle(g, dist, prec) for g in groupes]

        for i, g in enumerate(groupes):
            for n in g:
                clusters_noeuds[n] = numero_global + i

        numero_global += len(groupes)

        # 3. affectation des agents aux clusters (si plusieurs agents
        #    partagent un cluster, ils sont repartis le long du cycle)
        par_cluster = {}
        for j, agent in enumerate(agents_comp):
            par_cluster.setdefault(j % len(groupes), []).append(agent)

        for i, liste in par_cluster.items():
            cycle = cycles[i]

            for rang, agent in enumerate(liste):
                decalage = (rang * len(cycle)) // len(liste)
                circuit = cycle[decalage:] + cycle[:decalage]
                circuit.append(circuit[0])  # boucle fermee

                circuits_agents[agent.id] = circuit
                objectifs_agents[agent.id] = 1 if len(circuit) > 1 else 0

                # tp au depart du circuit
                agent.noeud_actuel = circuit[0]
                agent.x = circuit[0].x
                agent.y = circuit[0].y
                agent.destination = None
                agent.noeud_depart_trajet = circuit[0]
                agent.temps_trajet_total = 0.0
                agent.temps_trajet_ecoule = 0.0


def _doit_initialiser(agents):
    """Vrai si la liste d'agents a change depuis la derniere init
    (nouveau test du benchmark, agents ajoutes...)."""
    if not agents:
        return False

    if len(agents) != len(_agents_init):
        return True

    return any(a is not b for a, b in zip(agents, _agents_init))


# =====================================================================
# CHOIX DE LA DESTINATION (inchangee, sauf le test d'initialisation)
# =====================================================================

def choisir_destination(agent, agents, TEMPS_SIMULATION):
    if _doit_initialiser(agents):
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