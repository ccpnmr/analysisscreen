"""
AnalysisScreen programme
"""
#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2024"
__credits__ = ("Ed Brooksbank, Morgan Hayward, Victoria A Higman, Luca Mureddu, Eliza Płoskoń",
               "Timothy J Ragan, Brian O Smith, Daniel Thompson",
               "Gary S Thompson & Geerten W Vuister")
__licence__ = ("CCPN licence. See https://ccpn.ac.uk/software/licensing/")
__reference__ = ("Skinner, S.P., Fogh, R.H., Boucher, W., Ragan, T.J., Mureddu, L.G., & Vuister, G.W.",
                 "CcpNmr AnalysisAssign: a flexible platform for integrated NMR analysis",
                 "J.Biomol.Nmr (2016), 66, 111-124, https://doi.org/10.1007/s10858-016-0060-y")
#=========================================================================================
# Last code modification
#=========================================================================================
__modifiedBy__ = "$modifiedBy: Luca Mureddu $"
__dateModified__ = "$dateModified: 2024-11-20 20:00:20 +0000 (Wed, November 20, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2018-12-20 15:44:34 +0000 (Thu, December 20, 2018) $"
#=========================================================================================
# Start of code
#=========================================================================================

from ccpn.framework.Version import applicationVersion
from ccpn.framework.Application import ANALYSIS_SCREEN
from ccpn.AnalysisAssign.AnalysisAssign import Assign

from ccpn.util.decorators import logCommand
# from ccpn.pipes import loadedPipes

from ccpn.AnalysisScreen.pipes import _loadScreenPipes
_loadScreenPipes()  # load screen specific pipes


class Screen(Assign):
    """Root class for Screen application
    """
    applicationName = ANALYSIS_SCREEN
    applicationVersion = applicationVersion

    def _getUI(self):
        """Get the user interface
        :return a Ui instance
        """
        if self.args.interface == 'Gui':
            from ccpn.AnalysisScreen.gui.Gui import AnalysisScreenGui
            ui = AnalysisScreenGui(application=self)

        else:
            from ccpn.ui.Ui import NoUi
            ui = NoUi(application=self)

        return ui

    # EJB 27/11/24: merged Luca's - rename of modules.HitAnalysisGuiModule
    # GWV 9/2/24: Now in AnalysisScreen/gui/Gui.py
    # def _setupMenus(self):
    #     super()._setupMenus()
    #
    #     menuSpec = ('Screen',
    #                 [
    #                     ("Generate Mixtures...", self.showMixtureGenerationPopup, [('shortcut', 'gm')]),
    #                     ("Mixtures Analysis", self.showMixtureAnalysis, [('shortcut', 'mi')]),
    #                     (),
    #                     ("Pre-Screening Inspection...", self.showPreScreeningInspectionPopup, []),
    #                     ("Screening Pipeline", self.showScreeningPipeline, [('shortcut', 'pi')]),
    #                     ("Hit Analysis", self.showHitAnalysisModule, [('shortcut', 'ha')]),
    #                     ("QBindAnalysis", self.showQBindAnalysisModule, [('shortcut', 'qb')]),
    #                     (),
    #                     ("Decomposition (PCA)", self.showDecompositionModule, [('shortcut', 'de')]),
    #                     ]
    #                 )
    #
    #     self._addApplicationMenuSpec(menuSpec)
    #
    # def showMixtureGenerationPopup(self):
    #     """Show the Sample creation popup
    #     """
    #     from ccpn.AnalysisScreen.gui.popups.MixtureGenerationPopup import MixtureGenerationPopup
    #
    #     popup = MixtureGenerationPopup(parent=self.ui.mainWindow, mainWindow=self.ui.mainWindow)
    #     popup.exec_()
    #
    # def showPreScreeningInspectionPopup(self):
    #     from ccpn.AnalysisScreen.gui.popups.PreScreeningInspectionPopup import PreScreeningInspectionPopup
    #     popup = PreScreeningInspectionPopup(parent=self.ui.mainWindow, mainWindow=self.ui.mainWindow)
    #     popup.show()
    #     popup.raise_()
    #
    # @logCommand('application.')
    # def showMixtureAnalysis(self, position='bottom', relativeTo=None):
    #     """Display the Mixtures Analysis Module
    #     """
    #     from ccpn.AnalysisScreen.gui.modules.MixtureAnalysis import MixtureAnalysis
    #
    #     showSa = MixtureAnalysis(mainWindow=self.ui.mainWindow)
    #     self.ui.mainWindow._addModule(showSa, position=position, relativeTo=relativeTo)
    #     return showSa
    #
    # @logCommand('application.')
    # def showScreeningPipeline(self, position='bottom', relativeTo=None):
    #     """Display the Screening pipeLine Module
    #     """
    #     from ccpn.ui.gui.modules.PipelineModule import GuiPipeline
    #
    #     guiPipeline = GuiPipeline(mainWindow=self.ui.mainWindow, pipes=loadedPipes, templates=None)
    #     self.ui.mainWindow._addModule(guiPipeline, position='bottom')
    #     return guiPipeline
    #
    # @logCommand('application.')
    # def showHitAnalysisModule(self, position='top', relativeTo=None):
    #     """Display the Hit Analysis Module
    #     """
    #     from ccpn.AnalysisScreen.gui.modules.HitAnalysisGuiModule import HitsAnalysisGuiModule
    #
    #     self.showScreeningHits = HitsAnalysisGuiModule(mainWindow=self.ui.mainWindow)
    #     self.ui.mainWindow._addModule(self.showScreeningHits, position, None)
    #     return self.showScreeningHits
    #
    # @logCommand('application.')
    # def showQBindAnalysisModule(self, position='top', relativeTo=None):
    #     """Display the QBindAnalysis  Module
    #     """
    #     from ccpn.AnalysisScreen.gui.modules.QBindAnalysis import QBindAnalysis
    #     mo = QBindAnalysis(mainWindow=self.ui.mainWindow)
    #     self.ui.mainWindow._addModule(mo, position, None)
    #     return mo
    #
    # @logCommand('application.')
    # def showDecompositionModule(self):
    #     """Display the Decomposition Module
    #     """
    #     try:
    #         from ccpn.AnalysisMetabolomics.ui.gui.modules.PcaModule import PcaModule
    #
    #         pcaModule = PcaModule(mainWindow=self.ui.mainWindow)
    #         self.ui.mainWindow._addModule(pcaModule, position='bottom')
    #         return pcaModule
    #     except ImportError as ir:
    #         MessageDialog.showError("PCA Not Available", "The Metabolomics package is required for this module.")

    #########################################    End setup Menus      #############################################
