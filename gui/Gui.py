"""
AnalysisScreen Gui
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
__modifiedBy__ = "$modifiedBy: Geerten Vuister $"
__dateModified__ = "$dateModified: 2024-09-11 16:16:53 +0100 (Wed, September 11, 2024) $"
__version__ = "$Revision: 3.2.5 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: gvuister $"
__date__ = "$Date: 2024-02-09 10:28:40 +0000 (Fri, Feb 09, 2024) $"
#=========================================================================================
# Start of code
#=========================================================================================

from ccpn.AnalysisAssign.gui.Gui import AnalysisAssignGui

from ccpn.ui.gui.menus.MenuDefs import MACRO_MENU
from ccpn.ui.gui.menus._MenuItems import Menu, Action, Separator
from ccpn.ui.gui.widgets import MessageDialog

from ccpn.util.decorators import logCommand


class AnalysisScreenGui(AnalysisAssignGui):
    """Extended Gui interface for AnalysisScreen
    """

    def _getMenuDefs(self):
        """:return the MenuDefs instance; modified with AnalysisMetabolomics menu additions
        """
        menuDefs = super()._getMenuDefs()

        menuDef = \
    Menu('Screen',

        Action("Generate Mixtures...", self.showMixtureGenerationPopup, shortcut='gm'),
        Action("Mixtures Analysis", self.showMixtureAnalysis, shortcut='mi'),

        Separator(),
        Action("Pre-Screening Inspection...", self.showPreScreeningInspectionPopup),
        Action("Screening Pipeline", self.showScreeningPipeline, shortcut='pi'),
        Action("Hit Analysis", self.showHitAnalysisModule, shortcut='ha'),
        Action("QBindAnalysis", self.showQBindAnalysisModule, shortcut='qb'),

        Separator(),
        Action("Decomposition (PCA)", self.showDecompositionModule, shortcut='de'),

    )  # end Menu Screen

        # put it before the MACRO_MENU
        menuDefs.insertBefore([MACRO_MENU], menuDef=menuDef)

        return menuDefs

    def showMixtureGenerationPopup(self):
        """Show the Sample creation popup
        """
        from ccpn.AnalysisScreen.gui.popups.MixtureGenerationPopup import MixtureGenerationPopup

        popup = MixtureGenerationPopup(parent=self.mainWindow, mainWindow=self.mainWindow)
        popup.exec_()

    def showPreScreeningInspectionPopup(self):
        from ccpn.AnalysisScreen.gui.popups.PreScreeningInspectionPopup import PreScreeningInspectionPopup
        popup = PreScreeningInspectionPopup(parent=self.mainWindow, mainWindow=self.mainWindow)
        popup.show()
        popup.raise_()

    @logCommand('ui.')
    def showMixtureAnalysis(self, position='bottom', relativeTo=None):
        """Display the Mixtures Analysis Module
        """
        from ccpn.AnalysisScreen.gui.modules.MixtureAnalysis import MixtureAnalysis

        showSa = MixtureAnalysis(mainWindow=self.mainWindow)
        self.mainWindow._addModule(showSa, position=position, relativeTo=relativeTo)
        return showSa

    @logCommand('ui.')
    def showScreeningPipeline(self, position='bottom', relativeTo=None):
        """Display the Screening pipeLine Module
        """
        from ccpn.ui.gui.modules.PipelineModule import GuiPipeline
        from ccpn.pipes import loadedPipes

        guiPipeline = GuiPipeline(mainWindow=self.mainWindow, pipes=loadedPipes, templates=None)
        self.mainWindow._addModule(guiPipeline, position='bottom')
        return guiPipeline

    @logCommand('ui.')
    def showHitAnalysisModule(self, position='top', relativeTo=None):
        """Display the Hit Analysis Module
        """
        from ccpn.AnalysisScreen.gui.modules.HitAnalyisGuiModule import HitsAnalysisGuiModule

        self.showScreeningHits = HitsAnalysisGuiModule(mainWindow=self.mainWindow)
        self.mainWindow._addModule(self.showScreeningHits, position, None)
        return self.showScreeningHits

    @logCommand('ui.')
    def showQBindAnalysisModule(self, position='top', relativeTo=None):
        """Display the QBindAnalysis  Module
        """
        from ccpn.AnalysisScreen.gui.modules.QBindAnalysis import QBindAnalysis
        mo = QBindAnalysis(mainWindow=self.mainWindow)
        self.mainWindow._addModule(mo, position, None)
        return mo

    @logCommand('ui.')
    def showDecompositionModule(self):
        """Display the Decomposition Module
        """
        try:
            from ccpn.AnalysisMetabolomics.ui.gui.modules.PcaModule import PcaModule

            pcaModule = PcaModule(mainWindow=self.mainWindow)
            self.mainWindow._addModule(pcaModule, position='bottom')
            return pcaModule
        except ImportError as ir:
            MessageDialog.showError("PCA Not Available", "The Metabolomics package is required for this module.")
