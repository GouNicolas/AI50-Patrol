from utils import *

from tkinter import Tk, filedialog, simpledialog
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pygame

from algorithme.egoiste_voleur import choisir_destination


derniers_passages_liaisons = {} # arete (id1, id2) -> couleur du dernier agent passe

# stats de debug : temps d'attente du noeud a chaque arrivee, par agent
AFFICHAGE_STAT = False
INFO_test = [[] for _ in range(NB_AGENTS)]

def choisir_fichier_graphe():
    fenetre = Tk()
    fenetre.withdraw()

    chemin = filedialog.askopenfilename(
        title="ouvrir un graphe",
        initialdir=DOSSIER_GRAPHES,
        filetypes=[
            ("fichiers graph", "*.graph"),
            ("tous les fichiers", "*.*")
        ]
    )

    fenetre.destroy()
    return chemin

def afficher_agents(screen, agents, font):
    for a in agents:
        pos = (int(a.x), int(a.y))
        pygame.draw.circle(screen, a.couleur, pos, RAYON_AGENT)

        txt = font.render(f"a{a.id}", True, (255, 255, 255))
        screen.blit(txt, (a.x + 10, a.y))

def enregistrer_arrivee(agent):
    # colore l'arete que l'agent vient de parcourir
    cle_arc = tuple(sorted([agent.noeud_depart_trajet.id, agent.noeud_actuel.id]))
    derniers_passages_liaisons[cle_arc] = agent.couleur

    if AFFICHAGE_STAT:
        INFO_test[agent.id].append(agent.noeud_actuel.temps_visites[-1])
        if sum(len(l) for l in INFO_test) % 1500 == 0:
            affichage_stat_agent(INFO_test)

def affichage_stat_agent(L):
    for k in range(10):

        print(k)
        print("moy : ", statistics.mean(L[k]))
        print("med : ", statistics.median(L[k]))
        print("max : ", max(L[k]))
        print("min : ", min(L[k]))


        plt.plot(L[k], marker='o', linestyle='-', color='b', label='Valeurs')

        # 2. Personnaliser le graphique
        plt.title("Visualisation des valeurs de la liste")
        plt.xlabel("Index (Position dans la liste)")
        plt.ylabel("Valeurs / Notes")
        plt.grid(True) # Ajoute un quadrillage de fond
        plt.legend()

        # 3. Afficher le graphique à l'écran
        plt.show()

        print()


def afficher_liaisons(screen, noeuds, agents):
    Arcs_dessines  = set()

    for n in noeuds:
        for l in n.liaisons:
            cle = tuple(sorted([n.id, l.cible.id]))
            if cle not in Arcs_dessines :
                # modif en fonc de l'agent
                couleur_arc = derniers_passages_liaisons.get(cle, (60, 60, 60))
                epaisseur = 2 if cle in derniers_passages_liaisons else 1

                pygame.draw.line(screen, couleur_arc, n.position(), l.cible.position(), epaisseur)
                Arcs_dessines .add(cle)


def afficher_graphe(screen, noeuds, agents, font):
    if AFFICHER_LIAISONS:
        afficher_liaisons(screen, noeuds, agents)

    for n in noeuds:
        ratio = min(n.temps_non_visite / TEMPS_MAX, 1.0)
        r = int(255 * ratio)
        v = int(255 * (1 - ratio))
        col = (r, v, 0)

        pygame.draw.circle(screen, col, n.position(), RAYON_NOEUD)

        txt = font.render(str(n.id), True, (255, 255, 255))
        screen.blit(txt, (n.x + 12, n.y - 10))

def lancer_algo():
    global AFFICHER_LIAISONS
    pygame.init()
    screen = pygame.display.set_mode((LARGEUR, HAUTEUR))
    pygame.display.set_caption("simulasion d'agent")
    clock = pygame.time.Clock()
    temps_simu = 0

    font_noeuds = pygame.font.SysFont(None, 20)
    font_agents = pygame.font.SysFont(None, 18)

    chemin_graphe = choisir_fichier_graphe()

    if chemin_graphe:
        try:
            graphe = Graphe.depuis_fichier(chemin_graphe)
        except (ET.ParseError, OSError, ValueError):
            graphe = Graphe.aleatoire(NB_NOEUDS)
    else:
        graphe = Graphe.aleatoire(NB_NOEUDS)

    Positions_depart = [random.choice(graphe.noeuds).id for _ in range(NB_AGENTS)]
    Agents = creer_agents(graphe, Positions_depart)

    """
    for agent in Agents:
        print(
            f"Après init : agent {agent.id}, "
            f"position={agent.noeud_actuel.id}, "
            f"destination={agent.destination.id if agent.destination else None}"
        )
    """

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_l:
                    AFFICHER_LIAISONS = not AFFICHER_LIAISONS

        dt = clock.get_time() / 1000.0
        temps_simu += dt


        graphe.vieillir(dt)

        for a in Agents:
            if a.destination is None:
                choisir_destination(a, Agents, TEMPS_SIMULATION)
            if a.avancer(dt):
                enregistrer_arrivee(a)

        screen.fill((25, 25, 25))
        afficher_graphe(screen, graphe.noeuds, Agents, font_noeuds)
        afficher_agents(screen, Agents, font_agents)

        pygame.display.flip()
        clock.tick(FPS)

        if temps_simu >= TEMPS_SIMULATION:
            running = False

    pygame.quit()

    moy, max_t = graphe.idleness()

    if moy is not None:
        print(f"temps simu: {TEMPS_SIMULATION}s")
        print(f"nb visites: {len(graphe.intervalles())}")
        print(f"idlenes moy: {moy:.2f}s")
        print(f"idlenes max: {max_t:.2f}s")


if __name__ == "__main__":
    lancer_algo()