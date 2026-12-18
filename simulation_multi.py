from utils import *

import importlib.util
import glob
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from tkinter import Tk, filedialog, simpledialog
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def charger_algorithme(chemin, numero):
    nom_module = f"algo_test_{numero}"

    spec = importlib.util.spec_from_file_location(nom_module, chemin)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module #return module et pas juste la fonction


def executer_test(graphe_base, positions_depart, algo, graine, temps_simulation, inclure_intervalles=False):
    random.seed(graine)

    graphe = graphe_base.copier()
    Agents = creer_agents(graphe, positions_depart)

    #supr dt_max = 1.0 / FPS car plus pas de temps fix pareil pour la suite
    temps_ecoule = 0.0

    while temps_ecoule < temps_simulation:
        #dt = min(dt_max, temps_simulation - temps_ecoule)

        #for n in Noeuds:
            #n.temps_non_visite += dt

        for agent in Agents:
            if agent.destination is None:
                algo(agent, Agents, temps_simulation)

            #agent.avancer(dt)

        #temps_ecoule += dt

        #AJOUT : on cherche le temps du prochain event (agent qui trouve dest)
        prochain_temps = temps_simulation
        for agent in Agents:
            if agent.destination is not None:
                temps_restant = agent.temps_trajet_total - agent.temps_trajet_ecoule

                # pour empecher pes dt = 0 à cause d'arrondi de float
                if temps_restant <= 0:
                    agent.avancer(temps_restant) # Nettoie et met l'agent à sa destination
                else:
                    temps_arrivee = temps_ecoule + temps_restant
                    if temps_arrivee < prochain_temps:
                        prochain_temps = temps_arrivee


        dt = prochain_temps - temps_ecoule
        if dt <= 0:
            dt = 0.001

        graphe.vieillir(dt)

        for agent in Agents:
            agent.avancer(dt)

        temps_ecoule = prochain_temps

        #temps_ecoule += dt

    idleness_moyenne, idleness_max = graphe.idleness()

    if inclure_intervalles:
        return idleness_moyenne, idleness_max, graphe.intervalles()
    return idleness_moyenne, idleness_max


def afficher_bilan(nom, resultats):
    Moyennes = [
        r[0] for r in resultats
        if r[0] is not None
    ]
    Maximums = [
        r[1] for r in resultats
        if r[1] is not None
    ]

    print(f"\nalgo : {nom}")
    if Moyennes:
        # idlenes moy : min, max et moy
        min_moy = min(Moyennes)
        max_moy = max(Moyennes)
        avg_moy = sum(Moyennes) / len(Moyennes)
        print(f"idlenes moy -> min: {min_moy:.2f}s, max: {max_moy:.2f}s, moy: {avg_moy:.2f}s")

        # idlenes max : min, max et moy
        min_max = min(Maximums)
        max_max = max(Maximums)
        avg_max = sum(Maximums) / len(Maximums)
        print(f"idlenes max -> min: {min_max:.2f}s, max: {max_max:.2f}s, moy: {avg_max:.2f}s")
    else:
        print("ancune visite enregister.")

#RAJOUT : affichage des noms des graphes
def visualiser_resultats(Resultats, noms_graphes=False, graph=False, mode=1):
    if not graph:
        return

    algos = list(Resultats.keys())

    if mode == 1:
        # MODE 1 : 2 abscisses (Idleness Moyenne et Maximum) avec des échelles séparées (twinx)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        num_algos = len(algos)
        colors = plt.cm.tab10(range(num_algos))

        for i, (nom_algo, res_list) in enumerate(Resultats.items()):
            moyennes = [r[0] for r in res_list if r[0] is not None]
            maximums = [r[1] for r in res_list if r[1] is not None]

            col = colors[i]
            for axe, valeurs, position in (
                (ax1, moyennes, i),
                (ax2, maximums, i)
            ):
                if valeurs:
                    axe.scatter(position - 0.15, min(valeurs), color=col, marker='o', s=90, zorder=3)
                    axe.scatter(position, sum(valeurs) / len(valeurs), color=col, marker='^', s=90, zorder=3)
                    axe.scatter(position + 0.15, max(valeurs), color=col, marker='s', s=90, zorder=3)

            ax1.plot([], [], color=col, marker='o', linestyle='None', markersize=8, label=nom_algo)

        for axe, titre, etiquette in (
            (ax1, "Idleness moyenne", "Idleness moyenne (secondes)"),
            (ax2, "Idleness maximale", "Idleness maximale (secondes)")
        ):
            axe.set_xticks(range(len(algos)))
            axe.set_xticklabels(algos, rotation=30, ha="right")
            axe.set_ylabel(etiquette)
            axe.set_title(titre)
            axe.grid(True, linestyle='--', alpha=0.4)

        ax1.legend(title="Algorithmes", loc='best', framealpha=0.9)
        ax2.legend(
            handles=[
                Line2D([], [], color="black", marker="o", linestyle="None", label="Minimum"),
                Line2D([], [], color="black", marker="^", linestyle="None", label="Moyenne"),
                Line2D([], [], color="black", marker="s", linestyle="None", label="Maximum")
            ],
            title="Statistiques",
            loc="best"
        )
        fig.tight_layout()
        plt.show()

    elif mode == 2:
        # MODE 2 : Courbe en pointillé pour la moyenne et zone remplie pour le max par test
        fig, ax = plt.subplots(figsize=(12, 6))

        for nom_algo, res_list in Resultats.items():
            tests = list(range(len(res_list)))
            moyennes = [r[0] if r[0] is not None else 0 for r in res_list]
            maximums = [r[1] if r[1] is not None else 0 for r in res_list]

            # Courbe moyenne en pointillé
            ligne, = ax.plot(tests, moyennes, linestyle='--', label=f"{nom_algo} (Moyenne)")
            couleur = ligne.get_color()

            # Courbe max et zone remplie
            ax.plot(tests, maximums, linestyle='-', color=couleur, alpha=0.8, label=f"{nom_algo} (Maximum)")
            ax.fill_between(tests, 0, maximums, color=couleur, alpha=0.12)

            ax.set_xticks(tests)
            ax.set_xticklabels(noms_graphes, rotation=30, ha='right')

        ax.set_title("Évolution de l'Idleness (Moyenne et Maximum) sur les tests de graphes")
        ax.set_xlabel("Numéro du Graphe / Test")
        ax.set_ylabel("Idleness (secondes)")
        ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()

def init_modul(module_algo):
    # AJOUT : réinitialisation des var glob du fichier encapsulé
    if hasattr(module_algo, 'initialise'):
        module_algo.initialise = False
    if hasattr(module_algo, 'circuits_agents'):
        module_algo.circuits_agents.clear()
    if hasattr(module_algo, 'objectifs_agents'):
        module_algo.objectifs_agents.clear()
    if hasattr(module_algo, 'clusters_noeuds'):
        module_algo.clusters_noeuds.clear()

#AJOUT : multiprocessing

def construire_graphe(source):
    # source = ("fichier", chemin) ou ("alea", i)
    # on reconstruit le graphe dans chaque worker plutot que de l'envoyer (pickle
    # recursif sur noeuds/liaisons -> risque de RecursionError sur gros graphes)
    type_source, valeur = source
    if type_source == "fichier":
        return Graphe.depuis_fichier(valeur)
    random.seed(2000 + valeur)
    return Graphe.aleatoire(NB_NOEUDS)


def init_worker():
    # 1 seul thread pour numpy/BLAS dans chaque worker (sinon les process se marchent dessus)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def tache_test(source, chemin_algo, numero, positions_depart, temps_simulation):
    # execute dans un process separe : on recharge l'algo -> module neuf,
    # donc variables globales (circuits_agents, _agents_init, ...) remises a zero
    try:
        graphe = construire_graphe(source)
        module_algo = charger_algorithme(chemin_algo, numero)
        return executer_test(
            graphe,
            positions_depart,
            module_algo.choisir_destination,
            graine=5000 + numero,
            temps_simulation=temps_simulation
        )
    except Exception:
        print(f"\nerreur {os.path.basename(chemin_algo)} sur test {numero} :\n{traceback.format_exc()}")
        return None, None


def comparer_algorithmes(graph, mode, max_workers=None):
    fenetre = Tk()
    fenetre.withdraw()

    Dossier = filedialog.askdirectory(
        title="choisir dossier des .graph",
        initialdir=DOSSIER_GRAPHES,
        parent=fenetre
    )
    if not Dossier:
        fenetre.destroy()
        return

    Fichiers_graphes = sorted(
        glob.glob(os.path.join(Dossier, "**", "*.graph"), recursive=True)
    )

    nb_aleatoires = simpledialog.askinteger(
        "graphes alea",
        "combiens de graphes généré aleatoirement ?",
        initialvalue=0,
        minvalue=0,
        parent=fenetre
    )
    if nb_aleatoires is None:
        fenetre.destroy()
        return

    # Selection des algoritmes (pas de limite)
    Fichiers_algos = filedialog.askopenfilenames(
        title="choisire les algos python a comparer",
        initialdir=DOSSIER_ALGOS,
        filetypes=[("fichiers python", "*.py")],
        parent=fenetre
    )

    fenetre.destroy()

    if len(Fichiers_algos) < 1:
        print("il faut au moins 1 fichiez .py pour comparer")
        return

    # on ne garde que les chemins : un module n'est pas transmissible a un autre process
    Algos = [(os.path.basename(path), path) for path in Fichiers_algos]

    Sources = [
        (os.path.relpath(chemin, Dossier), ("fichier", chemin))
        for chemin in Fichiers_graphes
    ] + [
        (f"graphe alea {i + 1}", ("alea", i))
        for i in range(nb_aleatoires)
    ]

    # preparation des taches (positions de depart et duree calculees ici, comme avant)
    Taches = []        # (numero, nom_graphe, source, positions, temps_simulation)
    for numero, (nom_graphe, source) in enumerate(Sources):
        graphe = construire_graphe(source)
        if not graphe.noeuds:
            continue

        random.seed(1000 + numero)
        Positions_depart = [
            random.choice(graphe.noeuds).id
            for _ in range(NB_AGENTS)
        ]
        temps_simulation = max(30, len(graphe.noeuds) / 4)
        Taches.append((numero, nom_graphe, source, Positions_depart, temps_simulation))

    if not Taches:
        return

    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 2) - 1)
        print(f"max_workers non specifié -> {max_workers} (cpu_count - 1)")

    # Resultats[nom_algo][k] = resultat du k-ieme graphe (ordre conserve)
    Resultats = {nom: [None] * len(Taches) for nom, _ in Algos}
    nb_total = len(Taches) * len(Algos)
    print(f"{nb_total} simulations sur {max_workers} process")

    if max_workers == 1:
        # mono process : tout dans le process principal, pas de cout de lancement de process.
        # tache_test recharge quand meme l'algo a chaque test (globales neuves), mais c'est
        # quasi gratuit : les imports lourds (numpy, sklearn...) restent en cache dans sys.modules
        nb_fini = 0
        for k, (numero, nom_graphe, source, positions, temps_sim) in enumerate(Taches):
            for nom_algo, chemin_algo in Algos:
                Resultats[nom_algo][k] = tache_test(source, chemin_algo, numero, positions, temps_sim)
                nb_fini += 1
                print(f"[{nb_fini}/{nb_total}] {nom_algo} / {nom_graphe}")
    else:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker) as executeur:
            futures = {}
            for k, (numero, nom_graphe, source, positions, temps_sim) in enumerate(Taches):
                for nom_algo, chemin_algo in Algos:
                    f = executeur.submit(tache_test, source, chemin_algo, numero, positions, temps_sim)
                    futures[f] = (nom_algo, k, nom_graphe)

            for nb_fini, f in enumerate(as_completed(futures), start=1):
                nom_algo, k, nom_graphe = futures[f]
                Resultats[nom_algo][k] = f.result()
                print(f"[{nb_fini}/{nb_total}] {nom_algo} / {nom_graphe}")

    print("\nbilan final")
    for nom_algo, _ in Algos:
        afficher_bilan(nom_algo, Resultats[nom_algo])
    Noms_graphes = [t[1] for t in Taches]
    visualiser_resultats(Resultats, noms_graphes=Noms_graphes, graph=graph, mode=mode)

if __name__ == "__main__":
    comparer_algorithmes(graph=True, mode=2) # max_workers=1

