import math
import random

import xml.etree.ElementTree as ET


import os

import colorsys
import statistics



# dossiers d'ouverture par defaut des filedialog (relatifs au projet)
DOSSIER_PROJET = os.path.dirname(os.path.abspath(__file__))
DOSSIER_GRAPHES = os.path.join(DOSSIER_PROJET, "Graphs")
DOSSIER_ALGOS = os.path.join(DOSSIER_PROJET, "algorithme")

# config de la simu
LARGEUR, HAUTEUR = 1000, 700
NB_NOEUDS = 100
NB_AGENTS = 10

DIST_MAX_LIAISON = 200 # dist max sur la carte pr connecter 2 noeuds
MAX_VOISINS = 4 # nb max de voisin par noeud
AFFICHER_LIAISONS = True

RAYON_NOEUD = 10
RAYON_AGENT = 8
FPS = 120

TEMPS_SIMULATION = 50 # en sec
TEMPS_MAX = 30 # temps pr passer du vert au rouge


class Liaison:
    def __init__(self, noeud_cible, poids):
        self.cible = noeud_cible
        self.poids = poids


class Noeud:
    def __init__(self, id, x, y):
        self.id = id
        self.x = x
        self.y = y
        self.temps_non_visite = 0
        self.temps_visites = []
        self.liaisons = []

    def position(self):
        return self.x, self.y

    def visiter(self):
        # enregistre le temps depuis le dernier passage puis remet le compteur a 0
        self.temps_visites.append(self.temps_non_visite)
        self.temps_non_visite = 0

class Agent:
    def __init__(self, id, noeud_depart):
        self.id = id
        self.noeud_actuel = noeud_depart
        self.destination = None
        self.x = noeud_depart.x
        self.y = noeud_depart.y
        self.vitesse = 10

        #RAJOUT : colore les agents avec des couleurs différentes
        nonbre_or = 0.618033988749895
        teinte = (id * nonbre_or) % 1.0
        r, g, b = colorsys.hsv_to_rgb(teinte, 0.9, 1.0)
        self.couleur = (int(r * 255), int(g * 255), int(b * 255))

        self.temps_trajet_total = 0
        self.temps_trajet_ecoule = 0
        self.noeud_depart_trajet = noeud_depart

        self.noeud_actuel.temps_non_visite = 0

        # passe a True des que l'agent a commence a se deplacer :
        # set_position_depart est alors interdit
        self.a_demarre = False

    def partir_vers(self, liaison):
        """Lance le trajet vers liaison.cible (liaison doit partir de noeud_actuel)."""
        self.a_demarre = True
        self.destination = liaison.cible
        self.noeud_depart_trajet = self.noeud_actuel
        self.temps_trajet_total = (
            liaison.poids / self.vitesse
            if self.vitesse > 0
            else float("inf")
        )
        self.temps_trajet_ecoule = 0.0
        

    def set_position_depart(self, noeud, liaison=None, avancement=0.0):
        """Place l'agent avant le debut de la simulation (initialisation d'un algo).

        - sans liaison : l'agent est pose sur noeud, sans destination ;
        - avec liaison (partant de noeud) : l'agent est pose sur l'arete,
          a avancement (entre 0 et 1) du trajet vers liaison.cible.

        Leve une RuntimeError si l'agent a deja commence a se deplacer.
        """
        if self.a_demarre:
            raise RuntimeError(
                f"set_position_depart appele sur l'agent {self.id} apres son premier "
                "deplacement : reserve a l'initialisation (utiliser partir_vers)."
            )

        self.noeud_actuel = noeud
        self.noeud_depart_trajet = noeud

        if liaison is None:
            self.destination = None
            self.x, self.y = noeud.x, noeud.y
            self.temps_trajet_total = 0.0
            self.temps_trajet_ecoule = 0.0
            return

        cible = liaison.cible
        self.destination = cible
        self.temps_trajet_total = (
            liaison.poids / self.vitesse
            if self.vitesse > 0
            else float("inf")
        )
        self.temps_trajet_ecoule = avancement * self.temps_trajet_total
        self.x = noeud.x + (cible.x - noeud.x) * avancement
        self.y = noeud.y + (cible.y - noeud.y) * avancement

    def avancer(self, dt):
        """Fait avancer l'agent de dt. Renvoie True s'il vient d'arriver a destination."""
        if self.destination is None:
            return False

        self.a_demarre = True
        self.temps_trajet_ecoule += dt
        ratio = min(self.temps_trajet_ecoule / self.temps_trajet_total, 1.0)

        self.x = self.noeud_depart_trajet.x + (self.destination.x - self.noeud_depart_trajet.x) * ratio
        self.y = self.noeud_depart_trajet.y + (self.destination.y - self.noeud_depart_trajet.y) * ratio

        if ratio < 1.0:
            return False

        self.x, self.y = self.destination.x, self.destination.y
        self.noeud_actuel = self.destination
        self.noeud_actuel.visiter()
        self.destination = None
        return True



def distance(n1, n2):
    return math.dist((n1.x, n1.y), (n2.x, n2.y))


class Graphe:
    def __init__(self, noeuds):
        self.noeuds = noeuds

    @classmethod
    def depuis_fichier(cls, chemin):
        arbre = ET.parse(chemin)
        racine = arbre.getroot()

        element_noeuds = racine.find("Nodes")

        Positions = []

        for element in element_noeuds.findall("Node"):
            position = element.get("Position")

            valeurs = [float(v.strip()) for v in position.split(",")]

            x, y, z = valeurs
            Positions.append((x, y, z))

        xs = [p[0] for p in Positions]
        zs = [p[2] for p in Positions]

        min_x, max_x = min(xs), max(xs)
        min_z, max_z = min(zs), max(zs)

        marge = 80
        largeur_utile = LARGEUR - 2 * marge
        hauteur_utile = HAUTEUR - 2 * marge

        Noeuds = []

        for i, (x, y, z) in enumerate(Positions):
            if max_x == min_x:
                px = LARGEUR / 2
            else:
                px = marge + (x - min_x) / (max_x - min_x) * largeur_utile

            if max_z == min_z:
                py = HAUTEUR / 2
            else:
                py = HAUTEUR - marge - (
                    (z - min_z) / (max_z - min_z) * hauteur_utile
                )

            Noeuds.append(Noeud(i, int(px), int(py)))

        element_liaisons = racine.find("Edges")

        if element_liaisons is not None:
            for element in element_liaisons.findall("Edge"):
                indices = element.get("Indices")

                valeurs = [int(v.strip()) for v in indices.split(",")]

                i, j = valeurs

                # RAJOUT : si poids dans le fichier, on l'utilise
                poids_attr = element.get("Weight")
                if poids_attr is not None:
                    poids = float(poids_attr.strip())
                else:
                    poids = math.dist(Positions[i], Positions[j])

                poids = max(poids, 0.001)

                Noeuds[i].liaisons.append(Liaison(Noeuds[j], poids))
                Noeuds[j].liaisons.append(Liaison(Noeuds[i], poids))

        return cls(Noeuds)

    @classmethod
    def aleatoire(cls, nb_noeuds):
        Noeuds = []
        for i in range(nb_noeuds):
            x = random.randint(80, LARGEUR - 80)
            y = random.randint(80, HAUTEUR - 80)
            Noeuds.append(Noeud(i, x, y))

        # RAJOUT : on fait en sorte que chaque point soit accessible
        noeuds_relies = [Noeuds[0]]
        noeuds_restants = set(Noeuds[1:])

        while noeuds_restants:
            meilleur_n = None
            meilleur_autre = None
            min_d = float("inf")

            for n in noeuds_restants:
                for autre in noeuds_relies:
                    d = distance(n, autre)
                    if d < min_d:
                        min_d = d
                        meilleur_n = n
                        meilleur_autre = autre

            poids = round(random.uniform(1.0, 5.0), 1)
            meilleur_n.liaisons.append(Liaison(meilleur_autre, poids))
            meilleur_autre.liaisons.append(Liaison(meilleur_n, poids))

            noeuds_relies.append(meilleur_n)
            noeuds_restants.remove(meilleur_n)

        for n in Noeuds:
            Candidats = []
            for autre in Noeuds:
                if n != autre:
                    d = distance(n, autre)
                    if d <= DIST_MAX_LIAISON:
                        Candidats.append((autre, d))

            Candidats.sort(key=lambda item: item[1])

            for voisin, dist_visuelle in Candidats[:MAX_VOISINS]:
                if len(n.liaisons) >= MAX_VOISINS:
                    break

                poids = round(random.uniform(1.0, 5.0), 1)

                if not any(l.cible == voisin for l in n.liaisons):
                    n.liaisons.append(Liaison(voisin, poids))
                if not any(l.cible == n for l in voisin.liaisons):
                    voisin.liaisons.append(Liaison(n, poids))

        return cls(Noeuds)

    def copier(self):
        # copie sans l'etat de simulation (temps de visite remis a 0)
        Correspondance = {}

        for n in self.noeuds:
            Correspondance[n.id] = Noeud(n.id, n.x, n.y)

        for n in self.noeuds:
            for liaison in n.liaisons:
                Correspondance[n.id].liaisons.append(
                    Liaison(Correspondance[liaison.cible.id], liaison.poids)
                )

        return Graphe(list(Correspondance.values()))

    # ---------- simulation ----------

    def vitesse_agents(self):
        Poids = [
            liaison.poids
            for n in self.noeuds
            for liaison in n.liaisons
        ]
        if not Poids:
            return 0.1
        return 4.0 * sum(Poids) / len(Poids)

    def vieillir(self, dt):
        for n in self.noeuds:
            n.temps_non_visite += dt

    def intervalles(self):
        Intervalles = []
        for n in self.noeuds:
            Intervalles.extend(n.temps_visites)
            if n.temps_non_visite > 0:
                Intervalles.append(n.temps_non_visite) # ajout du temps entre le dernier passage et la fin du chrono
        return Intervalles

    def idleness(self):
        """Renvoie (idleness moyenne, idleness max), ou (None, None) si aucun intervalle."""
        Intervalles = self.intervalles()
        if not Intervalles:
            return None, None
        return sum(Intervalles) / len(Intervalles), max(Intervalles)


def creer_agents(graphe, positions_depart):
    """Cree un agent par id de noeud de depart dans positions_depart."""
    vitesse = graphe.vitesse_agents()
    Par_id = {n.id: n for n in graphe.noeuds}

    Agents = []
    for i, id_depart in enumerate(positions_depart):
        a = Agent(i, Par_id[id_depart])
        a.vitesse = vitesse
        Agents.append(a)
    return Agents
