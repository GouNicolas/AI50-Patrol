import heapq
import random
#inspiré du pdf de
# Réglages de l'ACO (Pour l'instant j'ai repris les valeurs de l'article)
NB_COLONIES = 10
NB_ITERATIONS = 30
ALPHA = 1
BETA = 5
RHO = 0.8
Q = 100
PHEROMONE_INIT = 0.01

# Réglages de l'algorithme évolutionnaire (dispersion)
TAILLE_POPULATION = 50
NB_GENERATIONS = 100
PROBA_MUTATION = 0.05

# Mémoire du module, remise à zéro par le simulateur entre deux graphes
circuits_agents = {}
objectifs_agents = {}
initialise = False


# Retrouve tous les noeuds du graphe à partir des positions des agents
def recuperer_noeuds(agents):
    noeuds = {}
    pile = [a.noeud_actuel for a in agents]
    while pile:
        noeud = pile.pop()
        if noeud.id not in noeuds:
            noeuds[noeud.id] = noeud
            pile.extend(l.cible for l in noeud.liaisons)
    return noeuds


# Calcule le plus court chemin d'un noeud vers tous les autres
def dijkstra(noeuds, depart):
    dist = {depart: 0}
    precedent = {}
    file = [(0, depart)]
    while file:
        cout, i = heapq.heappop(file)
        if cout > dist[i]:
            continue
        for l in noeuds[i].liaisons:
            j = l.cible.id
            nouveau = cout + l.poids
            if nouveau < dist.get(j, float("inf")):
                dist[j] = nouveau
                precedent[j] = i
                heapq.heappush(file, (nouveau, j))
    return dist, precedent


# Reconstruit la liste des noeuds à traverser (sans le noeud de départ)
def chemin(precedents, depart, arrivee):
    resultat = []
    while arrivee != depart:
        resultat.append(arrivee)
        arrivee = precedents[depart][arrivee]
    return resultat[::-1]


# Étape 1 : cherche des noeuds éloignés les uns des autres, un par agent
def disperser(ids, dist, nb):
    nb = min(nb, len(ids))

    def score(individu):
        return sum(
            min((dist[i][j] for j in individu if j != i), default=0)
            for i in individu
        )

    population = [random.sample(ids, nb) for _ in range(TAILLE_POPULATION)]

    for _ in range(NB_GENERATIONS):
        poids = [score(p) + 1e-9 for p in population]
        enfants = []
        for _ in range(TAILLE_POPULATION):
            pere, mere = random.choices(population, weights=poids, k=2)
            genes = sorted(set(pere) | set(mere))
            enfant = random.sample(genes, nb)
            for k in range(nb):
                if random.random() < PROBA_MUTATION:
                    libres = [i for i in ids if i not in enfant]
                    if libres:
                        enfant[k] = random.choice(libres)
            enfants.append(enfant)
        population = sorted(population + enfants, key=score, reverse=True)[:TAILLE_POPULATION]

    return population[0]


# Une colonie : les fourmis se partagent les noeuds à tour de rôle.
# Un noeud proche et avec bcp de phéromones a plus de chances
def construire_tournees(departs, ids, attrait, pheromones):
    tournees = [[d] for d in departs]
    restants = [i for i in ids if i not in departs]
    while restants:
        for tournee in tournees:
            if not restants:
                break
            i = tournee[-1]
            poids = [pheromones[i][j] ** ALPHA * attrait[i][j] for j in restants]
            suivant = random.choices(restants, weights=poids)[0]
            tournee.append(suivant)
            restants.remove(suivant)
    return tournees


# Transforme une tournée en boucle qui suit les vraies chemins du graphe
def construire_boucle(tournee, precedents):
    boucle = []
    for i, j in zip(tournee, tournee[1:] + tournee[:1]):
        boucle.extend(chemin(precedents, i, j))
    if not boucle:
        i = tournee[0]
        voisins = [j for j, p in precedents[i].items() if p == i and j != i]
        if voisins:
            boucle = [voisins[0], i]
    return boucle


# Simule les agents et renvoie l'idleness moyenne
def evaluer(trajets, departs, ids, dist, horizon):
    passages = []
    for depart, (approche, boucle) in zip(departs, trajets):
        position = depart
        temps = 0
        k = 0
        while True:
            if k < len(approche):
                suivant = approche[k]
            elif boucle:
                suivant = boucle[(k - len(approche)) % len(boucle)]
            else:
                break
            temps += dist[position][suivant]
            if temps > horizon:
                break
            passages.append((temps, suivant))
            position = suivant
            k += 1

    dernier = {i: 0 for i in ids}
    total = 0
    for temps, i in sorted(passages):
        total += (temps - dernier[i]) ** 2 / 2
        dernier[i] = temps
    total += sum((horizon - dernier[i]) ** 2 / 2 for i in ids)

    return total / (horizon * len(ids))


# Calcule une seule fois les trajets de tous les agents
def initialisation(agents, duree):
    global initialise

    circuits_agents.clear()
    objectifs_agents.clear()

    noeuds = recuperer_noeuds(agents)
    ids = sorted(noeuds)
    dist = {}
    precedents = {}
    for i in ids:
        dist[i], precedents[i] = dijkstra(noeuds, i)

    # Chaque agent reçoit le noeud de dispersion libre le plus proche
    cibles = disperser(ids, dist, len(agents))
    libres = cibles[:]
    departs = []
    arrivees = []
    for agent in agents:
        position = agent.noeud_actuel.id
        cible = min(libres or cibles, key=lambda c: dist[position][c])
        if cible in libres:
            libres.remove(cible)
        departs.append(position)
        arrivees.append(cible)

    approches = [chemin(precedents, d, a) for d, a in zip(departs, arrivees)]
    attrait = {i: {j: (1 / dist[i][j]) ** BETA for j in ids if j != i} for i in ids}
    pheromones = {i: {j: PHEROMONE_INIT for j in ids} for i in ids}
    horizon = duree * agents[0].vitesse

    meilleur_score = float("inf")
    meilleurs_trajets = None

    # Étape 2 : les colonies sont en compétition, on garde la meilleure
    for _ in range(NB_ITERATIONS):
        colonies = []
        for _ in range(NB_COLONIES):
            tournees = construire_tournees(arrivees, ids, attrait, pheromones)
            trajets = [
                (approche, construire_boucle(tournee, precedents))
                for approche, tournee in zip(approches, tournees)
            ]
            score = evaluer(trajets, departs, ids, dist, horizon)
            colonies.append((score, tournees))
            if score < meilleur_score:
                meilleur_score = score
                meilleurs_trajets = trajets

        # Évaporation des phéromones
        for i in ids:
            for j in ids:
                pheromones[i][j] *= RHO

        # Dépôt : plus l'idleness est faible, plus le dépôt est fort
        for score, tournees in colonies:
            for tournee in tournees:
                for i, j in zip(tournee, tournee[1:] + tournee[:1]):
                    pheromones[i][j] += Q / score
                    pheromones[j][i] += Q / score

    for agent, trajet in zip(agents, meilleurs_trajets):
        circuits_agents[agent.id] = trajet
        objectifs_agents[agent.id] = 0

    initialise = True


# Appelée par le simulateur : donne le prochain noeud à l'agent. Il va d'abord à son noeud de dispersion, puis répète sa boucle
def choisir_destination(agent, agents, TEMPS_SIMULATION):
    if not initialise:
        initialisation(agents, TEMPS_SIMULATION)

    if agent.destination is not None:
        return

    approche, boucle = circuits_agents[agent.id]
    k = objectifs_agents[agent.id]

    if k < len(approche):
        suivant = approche[k]
    elif boucle:
        suivant = boucle[(k - len(approche)) % len(boucle)]
    else:
        return

    liaison = min(
        (l for l in agent.noeud_actuel.liaisons if l.cible.id == suivant),
        key=lambda l: l.poids
    )

    objectifs_agents[agent.id] = k + 1
    agent.destination = liaison.cible
    agent.noeud_depart_trajet = agent.noeud_actuel
    agent.temps_trajet_total = liaison.poids / agent.vitesse
    agent.temps_trajet_ecoule = 0.0