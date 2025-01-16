#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2025"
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
__dateModified__ = "$dateModified: 2025-01-16 16:16:28 +0000 (Thu, January 16, 2025) $"
__version__ = "$Revision: 3.2.12 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2017-04-07 10:28:42 +0000 (Fri, April 07, 2017) $"
#=========================================================================================
# Start of code
#=========================================================================================

# Warning:
# These Widgets are appositely created for the main HitAnalysis GUIModule.
# These are not meant to be used elsewhere.

######## core imports ########
import pandas as pd
import numpy as np
import math
from functools import partial
from collections import OrderedDict as od, defaultdict
from collections import defaultdict
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching import MatchingVariables as mv, HitAnalysisLib as hLib
from ccpn.util.Logging import getLogger
from ccpn.core.Peak import Peak
from ccpn.core.lib.ContextManagers import notificationEchoBlocking, notificationBlanking
from ccpn.AnalysisScreen.lib.experimentAnalysis.Common import _getReferencesFromSample
from ccpn.util.Common import makeIterableList, _getObjectsByPids, _getPidsFromObjects
from ccpn.util.Common import flattenLists
from ccpn.util.OrderedSet import OrderedSet
from ccpn.core.Substance import Substance
import re

######## gui/ui imports ########
from PyQt5 import QtCore, QtGui, QtWidgets
from ccpn.ui.gui.widgets.Base import Base
from ccpn.ui.gui.modules.CcpnModule import CcpnModule
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.widgets.LineEdit import LineEdit
from ccpn.ui.gui.widgets.CheckBox import CheckBox
from ccpn.ui.gui.widgets.PulldownList import PulldownList
from ccpn.ui.gui.widgets.Frame import Frame, ScrollableFrame
from ccpn.ui.gui.widgets.GuiTable import GuiTable, _getValueByHeader, _selectRowsOnTable, _colourTableByValue, _setValueByHeader
from ccpn.ui.gui.widgets.table.CustomPandasTable import CustomDataFrameTable
from ccpn.ui.gui.widgets.table._TableModel import _TableModel
from ccpn.ui.gui.widgets.Column import ColumnClass, Column
import ccpn.ui.gui.lib.GuiStripContextMenus as cm
from ccpn.ui.gui.widgets.ListWidget import ListWidget
from ccpn.ui.gui.widgets.DoubleSpinbox import ScientificDoubleSpinBox
from ccpn.ui.gui.widgets.CompoundWidgets import ScientificSpinBoxCompoundWidget
from ccpn.ui.gui.widgets.ButtonList import ButtonList
from ccpn.ui.gui.widgets.ScrollArea import ScrollArea
from ccpn.ui.gui.widgets.Widget import Widget
from ccpn.ui.gui.popups.Dialog import CcpnDialog
from ccpn.ui.gui.widgets.Menu import Menu
from ccpn.ui.gui.widgets.PlotterWidget import PlotterWidget
from ccpn.ui.gui.widgets.Icon import Icon
from ccpn.ui.gui.widgets.CompoundView import CompoundView
from ccpn.ui.gui.widgets import MessageDialog, BarGraphWidget as bg
from ccpn.util.Colour import hexToRgb, spectrumColours, rgbaRatioToHex
from ccpn.ui.gui.lib.mouseEvents import leftMouse, controlLeftMouse
from ccpn.ui.gui.widgets.Font import Font
import ccpn.ui.gui.guiSettings as gs
import pyqtgraph as pg
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.popups.Dialog import CcpnDialogMainWidget
from ccpn.ui.gui.widgets.PulldownListsForObjects import SpectrumGroupPulldown
from ccpn.ui.gui.widgets.CompoundWidgets import EntryCompoundWidget, CheckBoxCompoundWidget
from ccpn.ui.gui.widgets.ScatterPlotWidget import ScatterPlot, _ItemBC, ScatterSymbolsDict
from ccpn.ui.gui.widgets.MessageDialog import showWarning

###################################################################################
############  Custom Widgets used in the main HitAnalysis GUIModule ###############
###################################################################################

DefaultThreshould = 5.0
_SelectPeaksToAdd = 'Select any peaks to add to list.'
_SelectMatchesToAdd = 'Select any matching row to add to list.'
_DragAndDropOnto = 'Drag&Drop onto left to replace a peak.'
OtherPlots = 'Other Plots'
References = 'References'
Substances = 'Substances'
Samples = 'Samples'
Matches = 'Matches'
MatchesOnly = 'Matches Only'
DSName = 'Name'
LastSelectedReferences = 'LastSelectedReferences'
LastSelectedTargets = 'LastSelectedTargets'
LastSelectedReferenceSingleMatchIDs = 'LastSelectedReferenceSingleMatchIDs'
LastSelectedTargetSingleMatchIDs = 'LastSelectedReferenceTargetMatchIDs'
NewFromSelected = 'New from Selected'
c = rgbaRatioToHex(*gs.getColours()[gs.CCPNGLWIDGET_LABELLING])
GridPen = pg.functions.mkPen(c, width=1, style=QtCore.Qt.SolidLine)
GridFont = Font('Helvetica', 12, bold=False)
Colours = {v: k for k, v in spectrumColours.items()}

WarnBeforeOpeningSelectedItemCount = 30  # pop-up warning if more than this is selected

########## TEXTS ############

FlagMenuTitle = 'Flag Selected items'
AddPeaksWarning = "Add new Match", "Set current peaks first. " \
                                   "\nAdd peaks to current by selecting peaks from PeakTable(s) or SpectrumDisplay(s)"
FlagMenuToolTip = 'Set a flag to selected object(s)'

RelativeNoiseTipText = """Use one of these options to calculate the relative Signal to Noise ratio for a reference.
                          \nThe value will be determined by all available spectra and peaks matched to a reference.""",

PlaceHolderTipText = """Add empty placeholders to organise Substances and Samples from your project on their tables.
                        \nThis will allow the HitAnalyis module table to display all spectra in the correct order,
                         \nfacilitating the manual/semi-automatic analysis.
                         \nTo enable this feature is required to provide the Control and Target SpectrumGroup and the
                          project must contain Samples/Substances loaded from an Excel lookup file."""

WarningLargeMultipleSelection = """Do you want to continue displaying all selected spectra?
                                \n(You might want to disable "Show all Spectra on multi-selection" from 
                                the Appearance tab in the Settings)"""

# CreateReport = 'Create Report...'

def _addFlagsToContextMenu(obj, flagMenu):
    if flagMenu is not None:
        for label, colour in mv.HitFlags.items():
            flagMenu.addItem(label, icon=Icon(color=colour), callback=obj._flagMenuCallback)
        flagMenu.addItem(mv.REMOVEFLAG, callback=partial(obj._flagMenuCallback, True))


def _openLinkedSpectraOnNewDisplay(table):
    allSpectra = table._getSpectraFromSelection()
    spectra = list(OrderedSet(flattenLists(list(allSpectra.values()))))
    if len(spectra) > 0:
        spectrumDisplay = table.moduleParent._openNewSpectrumDisplay(spectra[0])
        table.moduleParent._displaySpectra(spectra, spectrumDisplays=[spectrumDisplay])


# custom table callbacks

def _resizeColumnWidths(table):
    columnsWidths = {}
    for i in table._columnsDefs:
        columnsWidths.update({i: table._columnsDefs[i].get(WIDTH)})
    table._setColumnWidths(columnsWidths)


def _getHiddenColumns(table):
    hidden = []
    for i in table._columnsDefs:
        if table._columnsDefs[i].get(HIDDEN):
            hidden.append(i)
    return hidden


def _showSelectedSpectra(table, referencesSpectra=None):
    """
    Common callback called from Substance/Sample table. Display spectra based on table.
    """
    showMultiSelectedSpectra = table.moduleParent._showMultiSelectedSpectraCheckBox.get()
    selectedItems = table.getSelectedObjects()
    if selectedItems:
        if not showMultiSelectedSpectra:
            selectedItems = [table.getSelectedObjects()[0]]
        spectraDict = table._getSpectraFromSelection(selectedObjects=selectedItems)
        orderedSpectra = list(OrderedSet(flattenLists(list(spectraDict.values()))))
        if referencesSpectra is not None:
            orderedSpectra = list(OrderedSet(referencesSpectra + orderedSpectra))
        if showMultiSelectedSpectra:
            isToDisplay = True
            if len(selectedItems) > WarnBeforeOpeningSelectedItemCount:  # just avoid entering in a time-consuming operation
                isToDisplay = MessageDialog.showYesNo('Large multiple selection', WarningLargeMultipleSelection)
            if isToDisplay:
                table.moduleParent._displaySpectra(orderedSpectra)
        else:
            table.moduleParent._displaySpectra(orderedSpectra)


class _ExtraPlots(Widget):
    """
    """

    def __init__(self, parent, moduleParent, **kwds):
        """
        """
        Widget.__init__(self, parent, setLayout=True, **kwds)
        self.moduleParent = moduleParent
        self.leftFrame = Frame(self, setLayout=True, grid=(0, 0))
        self.rightFrame = Frame(self, setLayout=True, grid=(0, 1))
        self.otherPlotsLabel = Label(self.leftFrame, 'Density plots', grid=(0, 0))
        self.otherPlotsButtonList = ButtonList(self.leftFrame,
                                               texts=['Total Binding Scores',
                                                      'Reference vs Target Delta shifts',
                                                      'Control vs Target Delta shifts',
                                                      'Total Binding Score vs Chemical Shifts',
                                                      'Custom...'],
                                               tipTexts=['Plot the Total Binding Scores using Boxes and Whiskers',
                                                         'Plot the Reference vs Target Delta shifts using a Distribution plot',
                                                         'Plot the Control vs Target Delta shifts using a Distribution plot',
                                                         'Plot the Total Binding Score vs Chemical Shifts using a KDE plot',
                                                         'Define a custom plot'],
                                               callbacks=[self._showTotalScoresBoxPlot,
                                                          self._showRefTargDeltaShiftsDistPlot,
                                                          self._showContTarDeltaShiftsDistPlot,
                                                          self._showCSBindScoreKDEPlot,
                                                          None],
                                               direction='v',
                                               setMinimumWidth=False,
                                               grid=(1, 0)
                                               )
        self.otherPlotsButtonList.buttons[-1].setEnabled(False)
        self.otherPlotsButtonList.setStyleSheet("Text-align:left")
        self.leftFrame.getLayout().setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.referenceText = 'Molecular Viewer'
        self.substanceDetailsLabel = Label(self.rightFrame, text=self.referenceText, grid=(0, 0))
        self.compoundFrame = Frame(self.rightFrame, setLayout=True, grid=(1, 0))
        self.scrollArea = ScrollArea(self, setLayout=True, grid=(0, 1))
        self.scrollArea.setWidgetResizable(True)
        self.scrollArea.setWidget(self.rightFrame)
        self.rightFrame.getLayout().setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)

    def _displayMolecules(self, substances=None):
        """  displays the molecules on compoundViewers """
        if self.moduleParent.project:
            if substances is None:
                substances = self.moduleParent.substanceTable._getSelectedSubstances()
            if len(substances) > 0:
                self._deleteMoleculeViewers()
                for i, substance in enumerate(substances):
                    smiles = substance.smiles
                    if smiles is not None:
                        w = Widget(self.compoundFrame, grid=(i + 1, 0), setLayout=True)
                        l = Label(w, text=substance.name, grid=(0, 0))
                        c = CompoundView(w, smiles=smiles, preferences=self.moduleParent.preferences, grid=(1, 0))
                        # c.setMaximumWidth(180)
                        c.resetView()

    def _deleteMoleculeViewers(self):
        """ """
        layout = self.compoundFrame.getLayout()
        items = [layout.itemAt(i) for i in range(layout.count())]
        if len(items) > 0:
            for item in items:
                item.widget().deleteLater()

    def _showMoleculeOnViewer(self, substance):
        """ Documentation """

        if substance is not None:
            if substance.smiles is not None:
                smiles = substance.smiles
                self.compoundView.setSmiles(smiles)

    def _showTotalScoresBoxPlot(self):
        """
        Plot the total binding scores using a box plot
        """
        data = self.moduleParent.data
        scores = data[mv.SpectrumHit_PeakScore]
        plotter = PlotterWidget()
        plotter.plotBoxAndWhisker(scores)
        plotter.show(windowTitle='Total binding scores distribution',
                     yAxisTitle='Total binding scores', size=(500, 500))

    def _showRefTargDeltaShiftsDistPlot(self):
        """
        Plot Reference | Target Delta shifts univariate distribution plot.
        """
        data = self.moduleParent.data
        deltas = data[mv.Reference_PeakDeltaShift]
        plotter = PlotterWidget()
        plotter.plotDistribution(deltas)
        plotter.show(windowTitle='Delta shifts univariate distribution plot',
                     xAxisTitle=' Reference | Target Delta shifts (ppm)',
                     yAxisTitle='Density', size=(500, 500))

    def _showContTarDeltaShiftsDistPlot(self):
        """
        Plot Control | Target Delta shifts univariate distribution plot.
        """
        data = self.moduleParent.data
        deltas = data[mv.Reference_PeakDeltaShift]
        plotter = PlotterWidget()
        plotter.plotDistribution(deltas)
        plotter.show(windowTitle='Delta shifts univariate distribution plot',
                     xAxisTitle=' Control | Target Delta shifts (ppm)',
                     yAxisTitle='Density', size=(500, 500))

    def _showCSBindScoreKDEPlot(self):
        """
        Total Binding Score | Chemical Shifts KDE.
        """
        data = self.moduleParent.data
        scores = data[mv.Reference_PeakDeltaShift]
        shifts = data[mv.Reference_PeakPosition]
        plotter = PlotterWidget()
        plotter.plotKDE(x=shifts, y=scores)
        plotter.show(windowTitle='Total Binding Score | Chemical Shifts, Kernel Density Estimate (KDE) plot ',
                     xAxisTitle='Chemical Shifts (Distribution)',
                     yAxisTitle='Total Binding Score (Distribution)', size=(500, 500))


class _HitScatterPlot(ScatterPlot):
    def __init__(self, moduleParent, application, dataFrame, **kwds):
        super().__init__(application=application, dataFrame=dataFrame, **kwds)

        self.moduleParent = moduleParent
        self.axesDefinitions = od([
            (mv.Hash, _ItemBC(
                    selectorName=mv.Hash,
                    headerValueName=mv.Serial,
                    headerPidName=mv.Reference_SubstancePid,
                    headerHexColour=mv.Reference_Flag_Colour,
                    )),
            (mv._SuBS_, _ItemBC(
                    selectorName=mv._SuBS,
                    headerValueName=mv.Reference_Score,
                    headerHexColour=mv.Reference_Flag_Colour,
                    )),
            (mv._SuDS_, _ItemBC(
                    selectorName=mv._SuDS,
                    headerValueName=mv.Reference_DisplacementScore,
                    headerHexColour=mv.Reference_Flag_Colour,
                    )),
            (mv._SuMS_, _ItemBC(
                    selectorName=mv._SuMS,
                    headerValueName=mv.Reference_MatchScore,
                    headerHexColour=mv.Reference_Flag_Colour,
                    )),
            (mv._RelSNR_, _ItemBC(
                    selectorName=mv._RelSNR,
                    headerValueName=mv.Control_Relative_SNR,
                    headerHexColour=mv.Reference_Flag_Colour,
                    )),
            ])
        self.setAxesDefinitions(self.axesDefinitions, updateWidgets=True)
        self._pidHeader = mv.Reference_SubstancePid
        self.dataSelectedSignal.connect(self._onDataSelected)
        self.flagMenu = None
        # if self.xAxisSelector.get() == self.yAxisSelector:
        self.yAxisSelector.select(mv.Reference_Score)

    def clear(self):
        self.dataFrame = pd.DataFrame()
        self.scatterPlot.clear()

    def _getPidsFromCallbackData(self, data):
        series = [x.get('object') for x in data]
        return self._getPidsFromSeries(series)

    def _getPidsFromSeries(self, series):
        pids = []
        df = pd.DataFrame(series)
        pidDf = df.get(self._pidHeader)
        if pidDf is not None:
            pids = pidDf.values
        return pids

    def _onDataSelected(self, series):
        pids = self._getPidsFromSeries(series)
        mode = self.moduleParent.viewMode
        substanceTable = self.moduleParent.substanceTable
        matchingTable = self.moduleParent.matchingTable
        if mode == Samples:
            if len(pids) < 20:
                matchingTable.selectRowsByValues(values=pids, headerName=self._pidHeader, doCallback=True)
            else:
                matchingTable.selectRowsByValues(values=pids, headerName=self._pidHeader, doCallback=False)
            # self.selectByPids(pids)
        else:
            if len(pids) < 20:
                substanceTable.selectRowsByValues(values=pids, headerName=self._pidHeader, doCallback=True)
            else:
                substanceTable.selectRowsByValues(values=pids, headerName=self._pidHeader, doCallback=False)

    def _changeROILineColour(self, value):
        """
        callback from pulldown colour
        """
        colour = Colours.get(value)
        pen = pg.functions.mkPen(hexToRgb(colour), width=2, style=QtCore.Qt.SolidLine)
        self.roiItem.setPen(pen)
        self.roiItem._penColour = value

    def _changePointColour(self, value):
        """
        callback from pulldown colour
        """
        colour = Colours.get(value)
        self.setPointColour(colour, overrideItemDef=False)

    def _changePointSymbol(self, value):
        """
        callback from pulldown symbol
        """
        symbolDict = ScatterSymbolsDict.get(value)
        if symbolDict is not None:
            symbol = symbolDict.get('symbol')
            self.setPointSymbol(symbol)

    def _changePointSize(self, size):
        """
        callback from spinbox
        """
        if size is not None:
            s = float(size)
            self.setPointSize(s)

    def _setLinkRoiCallback(self, value):
        state = self.moduleParent.roiLink.get()
        self.roiIsLinkedToSelection = state

    def setupContextMenu(self):
        """
        :return: extend the default menus
        """
        items = []
        items += self._getDefaultMenuItems()
        items += self._getFlagMenuItems()
        items += self._getExportMenuItems()
        items += [cm._SCMitem(name=NewFromSelected,
                              typeItem=cm.ItemTypes.get(cm.ITEM), icon=None,
                              toolTip='Create a new Screening dataset from selected objects',
                              callback=self._extractToNewDS)]
        return items

    def _getFlagMenuItems(self):
        """
        Creates default Export context menu items.
        """
        items = [
            cm._SCMitem(name=FlagMenuTitle,
                        typeItem=cm.ItemTypes.get(cm.MENU),
                        toolTip=FlagMenuToolTip,
                        stripMethodName='flagMenu',
                        callback=None),
            ]
        items = [itm for itm in items if itm is not None]
        return items

    def _extractToNewDS(self):
        """
        :return: Extract selected pid to a new dataTable
        """
        pids = [sel[mv.Reference_SubstancePid] for sel in self.selectedData]
        df = self.moduleParent.data
        sgDf = self.moduleParent.spectrumGroupsData
        _dataTable = self.moduleParent._dataTable
        if _dataTable:
            name = f'{_dataTable.name}-filtered'
            newDataTable = hLib.newDSFromSubstancesPids(parentDataTable=_dataTable, df=df, pids=pids, name=name, sgDict=sgDf)
            self.moduleParent._updateDataSetPulldown(selectObj=newDataTable)

    def _addSubMenus(self, mainMenu):
        """
        add subMenus
        """
        _addFlagsToContextMenu(self, self.flagMenu)

    def _flagMenuCallback(self, cleanFlag=False, *args):

        if len(self.selectedData) > 0:
            pids = self._getPidsFromSeries(self.selectedData)
            flag = self.sender().text()
            if cleanFlag:
                flag = None
            df = self.moduleParent.data
            newDf = hLib._setFlagLabelToReferences(df, pids, flag)
            self.moduleParent.data = newDf
            self._updateBrushes()


## Not in use.... keep as a temp example
# class _HitBarGraphWidget(bg.BarGraphWidget):
#     def __init__(self, parent, application, moduleParent, leftLabel='',bottomLabel='', **kwds):
#         super().__init__(parent, application=application, **kwds)
#
#     def _updateDataValues(self, threshold=None):
#         if not threshold:
#             threshold = self.xLine.pos().y()
#         df = self.moduleParent.substanceTable.dataFrame
#         dd = {}
#         if not df.empty:
#             if self.project:
#                 aboveCond = (df[mv.Reference_Score] > threshold) & (df[mv.Reference_isConfirmed] == True)
#                 belowCond = (df[mv.Reference_Score] < threshold) & (df[mv.Reference_isConfirmed] == True)
#                 notConfirmedCond = df[mv.Reference_isConfirmed] == False
#                 allAboveCond = df[mv.Reference_Score] > threshold
#                 dd.update({bg.AboveObjects :_getObjectsByPids(self.project, pidsAboveThr)})
#                 dd.update({bg.AllAboveObjects:_getObjectsByPids(self.project, pidsAllAboveThr)})
#                 dd.update({bg.BelowObjects :_getObjectsByPids(self.project, pidsBelowThr)})
#                 dd.update({bg.DisappearedObjects : _getObjectsByPids(self.project, pidsNotConfirm)})
#                 dd.update({bg.AboveY : (df[mv.Reference_Score][aboveCond]).values})
#                 dd.update({bg.BelowY : (df[mv.Reference_Score][belowCond]).values})
#                 dd.update({bg.DisappearedY : (df[mv.Reference_Score][notConfirmedCond]).values})
#                 dd.update({bg.AboveX : (df[mv.Serial][aboveCond]).values})
#                 dd.update({bg.BelowX : (df[mv.Serial][belowCond]).values})
#                 dd.update({bg.DisappearedX : (df[mv.Serial][notConfirmedCond]).values})
#                 dd.update({bg.AboveBrush : Colours.get(self.moduleParent.aboveThresholdColourBox.getText())})
#                 dd.update({bg.BelowBrush :  Colours.get(self.moduleParent.belowThresholdColourBox.getText())})
#                 dd.update({bg.DisappearedBrush: Colours.get(self.moduleParent.notConfirmedThresholdColourBox.getText())})
#                 dd.update({bg.DrawLabels: False})
#         return dd

XMIN = 'xMin'
XMAX = 'xMax'
YMIN = 'yMin'
YMAX = 'yMax'


class _ROILimits(Widget):
    """
    Widgets to set the ROI limits
    """
    xLs = [XMIN, XMAX]
    yLs = [YMIN, YMAX]

    def __init__(self, parent, moduleParent, roiValues=[0, 0, 0, 0], **kwds):
        """
        """
        Widget.__init__(self, parent, setLayout=True, **kwds)
        self.moduleParent = moduleParent
        self.plot = self.moduleParent.hitScatterPlot
        self.roiItem = self.plot.roiItem
        self.roiDefault = roiValues
        self.limitWidgets = []
        grids = [(h, v) for h in range(2) for v in range(2)]
        for l, grid in zip(self.xLs + self.yLs, grids):
            w = ScientificSpinBoxCompoundWidget(self, labelText=l, decimals=4, grid=grid)
            w.scientificSpinBox.valueChanged.connect(self._callback)
            self.limitWidgets += [w.scientificSpinBox]
        grid = [grids[-1][0] + 1, 1]
        self.defaultButton = ButtonList(self, texts=['Reset'], callbacks=[self._setDefaultCallback], grid=grid)

    def get(self):
        """
        :return: list of [xMin, xMax, yMin, yMax]
        """
        return [x.get() for x in self.limitWidgets]

    def setRoi(self, limits):
        """
        :param limits: list of 4 values [xMin, xMax, yMin, yMax]
        :return: set the values to the ROI on plot
        """
        if len(limits) != 4: return
        self.roiItem.setLimits(*limits)

    def set(self, limits):
        """
        :param limits: list of 4 values [xMin, xMax, yMin, yMax]
        :return: set the limits on the boxWidgets
        """
        _ = [x.set(l) for x, l in zip(self.limitWidgets, limits)]

    def _callback(self, *args):
        self.setRoi(self.get())

    def _roiMovedCallback(self, *args):
        ll = self.roiItem.getLimits()
        self._blockSignals(True)
        self.set(ll)
        self._blockSignals(False)

    def _blockSignals(self, abool):
        for i in self.limitWidgets:
            i.blockSignals(abool)

    def _setDefaultCallback(self):
        self.setRoi(self.roiDefault)


class _ListWidgetPair(Widget):

    def __init__(self, parent, moduleParent, **kwds):
        """
        """
        Widget.__init__(self, parent, setLayout=True, **kwds)
        self.moduleParent = moduleParent
        self.leftLabel = Label(self, 'Matching peaks', grid=(0, 0))
        self.rightLabel = Label(self, 'Current peaks', grid=(0, 1))
        self.leftList = ListWidget(self, multiSelect=True, acceptDrops=True, sortOnDrop=False,
                                   allowDuplicates=False, callback=self._leftSelection, grid=(1, 0), )
        self.rightList = ListWidget(self, multiSelect=False, contextMenu=True, acceptDrops=False, sortOnDrop=False,
                                    grid=(1, 1), )

        # set the drop source
        self.leftList.dropSource = self.rightList
        self.leftList.dropped.connect(self._itemDroppedOnLeft)
        self.leftList.itemSelectionChanged.connect(self._leftSelection)
        self.leftList.setSelectContextMenu()
        self.rightList.setSelectContextMenu()
        self.leftList.setContextMenu(self._leftContextMenu)
        self.rightList.setContextMenu(self._rightContextMenu)
        self.current = moduleParent.current

    def _addPeaksToList(self, listWidget, peaks, headerMsg=None):
        listWidget.clear()
        if headerMsg:
            self._addHeader(listWidget, _DragAndDropOnto)

        d = defaultdict(list)
        groups = []
        for peak in peaks:
            if peak is not None:
                sgs = peak.peakList.spectrum.spectrumGroups
                if len(sgs) > 0:
                    groups.append((sgs[0].name, peak.pid))
        for k, v in groups:
            d[k].append(v)
        for k, v in d.items():
            header = QtWidgets.QListWidgetItem(k)
            header.setFlags(QtCore.Qt.NoItemFlags)
            listWidget.addItem(header)
            for p in v:
                listWidget.addItem(p)

    def _addHeader(self, listWidget, msg):
        header = QtWidgets.QListWidgetItem(msg)
        header.setFlags(QtCore.Qt.NoItemFlags)
        listWidget.addItem(header)

    def _itemDroppedOnLeft(self, data):
        cancel = 'Cancel'
        onleftTexts = self.leftList.getTexts()
        droppedPeakPid = None
        if len(data) > 0:
            source = data[0].get('source')
            if isinstance(source, ListWidget):
                rls = self.rightList.getSelectedTexts()
                if len(rls) > 0:
                    droppedPeakPid = rls[-1]
                    # droppedPeak = self.moduleParent.project.getByPid(rtext)
        self.leftList._removeDuplicate()
        prefix = MessageDialog.showMulti(title='Dropping %s' % droppedPeakPid,
                                         message='Drop in the category: ',
                                         texts=[mv.Reference, mv.Control, mv.Target, mv.Displacer, cancel])

        if prefix == cancel:
            return

        selectedMatchingSeries = self.moduleParent.matchingTable.getSelectedObjects()
        if selectedMatchingSeries:
            if len(selectedMatchingSeries) > 0:
                selectedRow = selectedMatchingSeries[0]
                _ID = selectedRow[mv._ID]

                newData = hLib.replacePeak(df=self.moduleParent.data, index=_ID, newPeakPid=droppedPeakPid,
                                           project=self.moduleParent.project, columnPrefix=prefix + mv._)

                self.moduleParent.data = newData
                self.moduleParent.updateAll()

    def _leftContextMenu(self):
        contextMenu = Menu('', self, isFloatWidget=True)
        contextMenu.addItem("Remove selected", callback=self._removeSelected)
        contextMenu.addItem("Remove all", callback=self._removeAll)
        return contextMenu

    def _rightContextMenu(self):
        contextMenu = Menu('', self, isFloatWidget=True)
        contextMenu.addItem("Find Matches in tables", callback=self._selectMatching)
        return contextMenu

    def _selectMatching(self):
        MessageDialog.showNotImplementedMessage()

    def _removeSelected(self):
        """
        remove selected item from matches
        """
        pids = self.leftList.getSelectedTexts()

        for pid in pids:
            selectedSeries = self.moduleParent.matchingTable.getSelectedObjects()
            if selectedSeries is not None:
                _mainData = self.moduleParent.data
                _ids = [sel[mv._ID] for sel in selectedSeries]
                _mainData.set_index(_mainData[mv._ID], inplace=True, drop=False)
                for index in _ids:
                    row = _mainData.getRowByIndex(index)
                    columns = od([(mv.Reference_, mv.Reference_PeakPid),
                                  (mv.Target_, mv.Target_PeakPid),
                                  (mv.Control_, mv.Control_PeakPid),
                                  (mv.Displacer_, mv.Displacer_PeakPid)])
                    for prefix, columnName in columns.items():
                        if row[columnName] == pid:
                            newData = hLib.replacePeak(df=self.moduleParent.data, index=index, newPeakPid=None,
                                                       project=self.moduleParent.project, columnPrefix=prefix)
                            self.moduleParent.data = newData
                            break
                    break
        self.moduleParent.updateAll()

    def _leftSelection(self):
        pids = self.leftList.getSelectedTexts()
        peaks = [self.moduleParent.project.getByPid(x) for x in pids]
        if self.current:
            self.current.peaks = peaks

    def _removeAll(self):
        self.leftList.clear()
        self.moduleParent.matchingTable.removeSelectedRows()

    def clear(self):
        self.leftList.clear()
        self.rightList.clear()
        self._addHeader(self.rightList, _SelectPeaksToAdd)
        self._addHeader(self.leftList, _SelectMatchesToAdd)


def _oneLiner(theString):
    """ Remove returns from string. E.g. the one in column Headers"""
    return theString.replace("\n", " ")


def _makeTT(columName, tipText):
    """Make a TipText by joining Column name and tipText to same string """
    return f'{_oneLiner(columName)}\n{tipText}'


NAME = 'name'
GETTER = 'getter'
SETTER = 'setter'
TIPTEXT = 'tipText'
FORMAT = 'format'
WIDTH = 'width'
HIDDEN = 'hidden'


class _SubstanceTable(CustomDataFrameTable):
    """
    Table containing reference information. Scores and values are calculated on the fly from the main dataframe
    stored in datasets.
    """
    _defaultEditable = False
    className = '_SubstanceTable'
    OBJECT = 'object'
    TABLE = 'table'

    def __init__(self, parent, moduleParent, **kwds):

        self._columns = self._getColumns()
        super().__init__(parent, columns=self._columns, wordWrap=True, **kwds)
        self.moduleParent = moduleParent
        self._dataFrame = None
        self.dataFrameObject = None
        self.setSizePolicy(QtWidgets.QSizePolicy.MinimumExpanding, QtWidgets.QSizePolicy.Expanding)
        self.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        self.setMinimumHeight(100)
        # self.horizontalHeader().setFixedHeight(35)
        self._selectOverride = True
        self._selectionHeader = mv.Reference_Pid
        self.current = self.moduleParent.current
        self.project = self.moduleParent.project
        self._lastMark = None

    def _getColumns(self):
        """ Make the columns """
        columns = [
            Column(mv._SuName, mv.Reference_SubstanceName, tipText=_makeTT(mv._SuName, ''), columnWidth=100),
            Column(mv._SaName, mv.Sample_Name, tipText=_makeTT(mv._SaName, ''), columnWidth=70),
            Column(mv._SuBS, mv.Reference_Score, tipText=_makeTT(mv._SuBS, mv._rsTT), columnWidth=100, format=mv._SCORE_FORM),
            Column(mv._SuDS, mv.Reference_DisplacementScore, tipText=_makeTT(mv._SuDS, mv._sdstt), columnWidth=65, format=mv._SCORE_FORM),
            Column(mv._SuMS, mv.Reference_MatchScore, tipText=_makeTT(mv._SuMS, mv._cmstt), columnWidth=50, format=mv._SCORE_FORM),
            Column(mv._RelSNR, mv.Control_Relative_SNR, tipText=_makeTT(mv._RelSNR, 'Cumulative Signal to Noise ratio for Control Peaks'), columnWidth=50, format='%0.2f'),
            Column(mv.Flag, mv.Reference_Flag_Label, tipText=_makeTT(mv.Flag, mv._fitt), columnWidth=50),
            Column(mv.Reference_SubstancePid, mv.Reference_SubstancePid, ipText=_makeTT(mv.Reference_SubstancePid, ''), columnWidth=50),
            Column(mv._TaName, mv.SpectrumHit_Name, ipText=_makeTT(mv._TaName, ''), columnWidth=50, isHidden=True),
            Column(mv.Reference_Pid, mv.Reference_Pid, ipText=_makeTT(mv.Reference_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Control_Pid, mv.Control_Pid, ipText=_makeTT(mv.Control_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Target_Pid, mv.Target_Pid, ipText=_makeTT(mv.Target_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Displacer_Pid, mv.Displacer_Pid, ipText=_makeTT(mv.Displacer_Pid, ''), columnWidth=50, isHidden=True),
            ]
        return columns

    def clearSelection(self):
        self.moduleParent.matchingTable.clean()
        if self.current:
            self.current.peaks = []
        self.selectionModel().clearSelection()
        self.moduleParent.hitScatterPlot.selectByPids([])

    def selectionCallback(self, *args, **kwargs):
        if self.current:
            self.current.peaks = []
        parent = self.moduleParent
        selectedSeries = self.getSelectedObjects() or []
        _mainData = parent.data
        pids = [sel[mv.Reference_SubstancePid] for sel in selectedSeries]
        matchingDataFrame = parent.getMatchesDataForPids(pids)
        matchingDataFrame = hLib._removePlaceHolders(matchingDataFrame, )  #don't include placeholder on GUI
        matchingTable = parent.matchingTable
        matchingTable.dataFrame = matchingDataFrame
        matchingTable.selectFirstRow()
        referencesPids = matchingDataFrame[mv.Reference_Pid].dropna().unique()

        referencesSpectra = self.project.getObjectsByPids(referencesPids)
        self._displaySpectraOnSelection(referencesSpectra)
        parent.hitScatterPlot.selectByPids(pids)
        if parent.topRighTabtwidget.tabText(parent.topRighTabtwidget.currentIndex()) == OtherPlots:
            parent.otherPlotsWidget._displayMolecules()
        parent._lastTablesSelections.update({LastSelectedReferences: pids})
        substances = parent.substanceTable._getSelectedSubstances()
        if self.current:
            if list(self.current.substances) != list(substances):
                with notificationBlanking():
                    self.current.substances = substances

    def _displaySpectraOnSelection(self, referencesSpectra=None):
        if self.project:
            _showSelectedSpectra(self, referencesSpectra)

    def _getSpectraFromSelection(self, selectedObjects=None):
        """
        Get the spectra object for selected (rows) series on tables
        """
        spectra = {
            mv.Control  : [],
            mv.Target   : [],
            mv.Displacer: [],
            mv.Reference: [],
            }
        if self.project:
            selectedSeries = selectedObjects or self.getSelectedObjects() or []
            referenceSuPids = [sel[mv.Reference_Pid] for sel in selectedSeries]
            controlPids = [sel[mv.Control_Pid] for sel in selectedSeries]
            targetPids = [sel[mv.Target_Pid] for sel in selectedSeries]
            displacerPids = [sel[mv.Displacer_Pid] for sel in selectedSeries]
            referenceSubstances = _getObjectsByPids(self.project, referenceSuPids)
            spectra[mv.Reference] = [su.referenceSpectra[-1] for su in referenceSubstances if len(su.referenceSpectra) > 0]
            spectra[mv.Control] = _getObjectsByPids(self.project, controlPids)
            spectra[mv.Target] = _getObjectsByPids(self.project, targetPids)
            spectra[mv.Displacer] = _getObjectsByPids(self.project, displacerPids)
        return spectra

    def _getSelectedReferenceSubstancePids(self):
        selectedSeries = self.getSelectedObjects()
        if selectedSeries is not None:
            return [sel[mv.Reference_SubstancePid] for sel in selectedSeries]
        return []

    def _getSelectedSubstances(self):
        pids = self._getSelectedReferenceSubstancePids()
        objs = _getObjectsByPids(self.project, pids)
        return objs

    def _selectSubstances(self, substances, ignoreCurrent=False):
        pids = []
        selectedSubstances = self._getSelectedSubstances()
        if not ignoreCurrent:
            if list(self.current.substances) == list(selectedSubstances):
                return
        for substance in substances:
            if isinstance(substance, str):  #should be instance PID
                pids.append(substance)
            if isinstance(substance, Substance):
                pids.append(substance.pid)
        self.selectRowsByValues(values=pids,
                                headerName=self._selectionHeader,
                                doCallback=False)
        self.selectionCallback()  # Do callback only once

    def actionCallback(self, *args, **kwargs):
        # redo a selection
        self.selectionCallback()
        # MessageDialog.showNotImplementedMessage()

    def actionCheckBox(self, data):
        state = data.get('checked')
        row = data.get('object')
        referenceSuPid = row[mv.Reference_SubstancePid]
        df = hLib.setReferenceSubstanceConfirmed(self.moduleParent.data, referenceSuPid, state)
        self.moduleParent.data = df
        self.moduleParent.updateAll(updateDeltaShift=False, updateDeltaScores=False, )

    def _addunMatchedPeaks(self):
        df = self.moduleParent.data
        columnPrefix = mv.Reference_
        referencesPeakListPids = df[mv.Reference_PeakListPid].dropna().unique()
        for pid in referencesPeakListPids:
            df = hLib._addUnmatchedPeaksToDFfromPeakListPid(df, pid, self.moduleParent.project, columnPrefix)
        self.moduleParent.data = df

    def clean(self):
        self.dataFrame = pd.DataFrame()
        self.moduleParent.matchingTable.clean()

    @property
    def dataFrame(self):
        return self._dataFrame

    @dataFrame.setter
    def dataFrame(self, dataFrame):
        self._dataFrame = dataFrame
        self.build(dataFrame)

    @property
    def visibleDataFrame(self):
        df = self._displayedDf
        df[mv.Serial] = np.arange(1, len(df) + 1)
        return self._displayedDf

    def getRawVisibleDataFrame(self):
        """ Return the raw dataframe for the visible Substance. Ordered as the visibile table"""
        df = self.model()._getVisibleDataFrame(includeHiddenColumns=True)
        pids = df[mv.Reference_SubstancePid].values
        rawDf = self.dataFrame[self.dataFrame[mv.Reference_SubstancePid] == pids]
        return rawDf

    def getSelectedObjectsAsDataFrame(self):
        return pd.DataFrame(self.getSelectedObjects())

    def build(self, dataFrame):

        self.moduleParent.matchingTable.clean()
        self.setDataFrame(dataFrame)

    def _rebuild(self):
        self.build(self._dataFrame)

    def addTableMenuOptions(self, menu):
        super().addTableMenuOptions(menu)

        _actions = menu.actions()
        if _actions:
            _topMenuItem = _actions[0]
            _topSeparator = menu.insertSeparator(_topMenuItem)
            self.flagMenu = Menu(FlagMenuTitle, menu)
            _addFlagsToContextMenu(self, self.flagMenu)
            # move flags to the top of the list
            menu.insertMenu(_topSeparator, self.flagMenu)
            sa = menu.addAction('Open Linked Spectra on New Display',
                                partial(_openLinkedSpectraOnNewDisplay, self))
            menu.insertAction(_topMenuItem, sa)
            menu.insertSeparator(_topMenuItem)
            ra = menu.addAction('Export Raw Data', self._exportRawData)
            menu.moveActionAboveName(ra, 'Export Visible Table')
            reAct = menu.addAction('Create Report for Selected Substances', partial(self._createReportFromSubstances,'Selected'))
            reAct = menu.addAction('Create Report for Visible Substances',  partial(self._createReportFromSubstances,'Visible'))
            # reAct = menu.addAction('Create Report from All Substances', partial(self._createReportFromSubstances,'All'))
            _separator = menu.insertSeparator( _actions[-1])


    def _createReportFromSubstances(self, mode):
        '''
        :param mode: str. one of All,  Visible or Selected
        :return:
        '''
        pptxPath = self._getPPTxSavingPath()
        if not pptxPath:
            return
        from ccpn.util.Path import aPath
        from ccpn.util.pptx.pptx_templateMappers.ScreeningReportPPTxMapper import ScreeningReportTemplateMapper
        from ccpn.util.pptx.PPTxWriter import ScreeningPresentationWriter
        import ccpn.util.pptx.pptx_templateMappers.ScreeningReportPPTxMapper as screenReportMapper
        from ccpn.util.pptx.PPTxTemplateABC import loadPPTxTemplateMapperObjects, TEMPLATE_DIR_NAME
        from ccpn.framework.PathsAndUrls import userCcpnResourcesPath

        mo = self.moduleParent
        dataTable = mo._dataTable
        if mode == 'Visible':
            substanceTableDf = mo.substanceTable.getRawVisibleDataFrame()
        elif mode == 'Selected':
            substanceTableDf = mo.substanceTable.getSelectedObjectsAsDataFrame()
        else:
            substanceTableDf = mo.substanceTable.dataFrame

        pids = substanceTableDf[mv.Reference_SubstancePid].values
        # create the matching data for only the needed substances
        matchingDataFrame = mo.getMatchesDataForPids(pids)
        matchingDataFrame = hLib._removePlaceHolders(matchingDataFrame)  #don't include placeholder on GUI
        matchingTable = matchingDataFrame

        haModuleSettings = mo.hitAnalysis.getReportSettingsDict()
        pipelineSettingsGroup = dataTable.getMetadata(mv._HitAnalysisSourcePipeline) or {}
        spectrumGroupDataPaths = dataTable.getMetadata(mv.SGDataPaths) or {}

        data = {
            'substanceTable'             : substanceTableDf,
            'matchingTable'              : matchingTable,
            'dataTableName'              : dataTable.name,
            mv._HitAnalysisSourcePipeline: pipelineSettingsGroup,
            mv.SGDataPaths               : spectrumGroupDataPaths,
            mv.HitAnalysisSettings       : haModuleSettings,
            }

        ## get the mappers
        # 1) we check our default mappers and we get the names.
        # 2) we check if a custom mapper has been cloned in the .ccpn/pptx with the same name.
        # 3) if the custom mapper is available we load the py module and attempt to use the object (might be buggy/broken).
        # 4) load and use the standard mapper provided in the code base.
        mapperObj = None
        defaultMapperPath = aPath(screenReportMapper.__file__) # 1) we check our default mappers and we get the names.
        defaultMapperName = defaultMapperPath.name
        internalResourcesDirPath = userCcpnResourcesPath / TEMPLATE_DIR_NAME
        internalMapperPath = internalResourcesDirPath / defaultMapperName
        if internalMapperPath.exists(): # 2) we check if a custom mapper has been cloned in the .ccpn/pptx with the same name.
            try: # 3) if the custom mapper is available we load the py module and attempt to use the object (might be buggy/broken).
                mapperClasses = loadPPTxTemplateMapperObjects(internalMapperPath)
                if len(mapperClasses)>0:
                    mapperClass = mapperClasses[-1]
                    mapperObj = mapperClass()
            except Exception as loadingError:
                getLogger().warn(f'Error loading custom Screening mapper. {loadingError}')
        else:
            # 4) load and use the standard mapper provided in the code base.
            mapperObj = ScreeningReportTemplateMapper()

        if mapperObj is None:
            showWarning('Cannot Generate the Report', 'No valid template Mappers available.')
            return
        ppt = ScreeningPresentationWriter(mapperObj, 'ignore')
        ppt.setData(**data)
        ppt.buildFromTemplate()
        ppt.save(pptxPath)

    def _getPPTxSavingPath(self):
        from ccpn.ui.gui.widgets.FileDialog import PPTxFileDialog
        from ccpn.util.Path import aPath
        saveDialog = PPTxFileDialog(parent=None, acceptMode='save', fileFilter=".pptx;;")
        saveDialog._show()
        path = saveDialog.selectedFile()
        if path is not None:
            path = aPath(path).assureSuffix('pptx')
            return str(path)
        return None

    def _exportRawData(self):
        if self.moduleParent:
            self.moduleParent._exportRawData()

    def deleteObjFromTable(self):
        selected = self.getSelectedObjects()
        if len(selected) > 0:
            pids = self._getSelectedReferenceSubstancePids()
            # newDf = self.moduleParent.hitAnalysis.removeSubstancesData(pids)
            df = hLib._removeRowsByValues(self.moduleParent.data, pids, mv.Reference_SubstancePid)
            self.moduleParent.data = df

    def _flagMenuCallback(self, cleanFlag=False, *args):
        selected = self.getSelectedObjects()
        if len(selected) > 0:
            pids = self._getSelectedReferenceSubstancePids()
            flag = self.sender().text()

            if cleanFlag:
                flag = None
            df = self.moduleParent.data
            if flag == mv.EXCLUDED:
                newDf = hLib._setExcludedLabelToReferences(df, pids, )
            else:
                newDf = hLib._setFlagLabelToReferences(df, pids, flag)
            self.moduleParent.data = newDf

            # self.moduleParent.hitScatterPlot._updateBrushes()


class _SampleTable(CustomDataFrameTable):
    """
    Table containing Samples information. Scores and values are calculated on the fly from the main dataframe
    stored in datasets.
    """
    _defaultEditable = False
    className = '_SampleTable'
    OBJECT = 'object'
    TABLE = 'table'

    def __init__(self, parent, moduleParent, **kwds):

        self._columns = self._getColumns()
        super().__init__(parent, columns=self._columns, wordWrap=True, **kwds)
        self.moduleParent = moduleParent

        self.setSizePolicy(QtWidgets.QSizePolicy.MinimumExpanding, QtWidgets.QSizePolicy.Expanding)
        self.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        self.setMinimumHeight(100)
        # self.horizontalHeader().setFixedHeight(35)
        self._selectOverride = True
        self.current = self.moduleParent.current
        self.project = self.moduleParent.project
        self._selectionHeader = mv.Target_Pid

    def _getColumns(self):
        """ Make the columns """
        columns = [
            Column(mv._SaName, mv.Sample_Name, tipText=_makeTT(mv._SaName, ''), columnWidth=70),
            Column(mv._SaSS, mv.Spectral_Similarity, tipText=_makeTT(mv._SaSS, mv._sstt), columnWidth=70),
            Column(mv._SaBS, mv.SpectrumHit_Score, tipText=_makeTT(mv._SaBS, ''), columnWidth=70),
            Column(mv._SaDS, mv.SpectrumHit_DisplacementScore, tipText=_makeTT(mv._SaDS, ''), columnWidth=70),
            Column(mv._SaSC, mv.Substance_Count, tipText=_makeTT(mv._SaSC, mv._ttSaSC), columnWidth=60, format='%0.4f'),
            Column(mv._TaName, mv.Substance_Count, tipText=_makeTT(mv._TaName, ''), columnWidth=50, isHidden=True),
            Column(mv.Control_Pid, mv.Control_Pid, tipText=_makeTT(mv.Control_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Target_Pid, mv.Target_Pid, tipText=_makeTT(mv.Target_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Displacer_Pid, mv.Displacer_Pid, tipText=_makeTT(mv.Displacer_Pid, ''), columnWidth=50, isHidden=True),
            ]

        return columns

    @property
    def dataFrame(self):
        return self._dataFrame

    @dataFrame.setter
    def dataFrame(self, dataFrame):
        self.build(dataFrame)

    @property
    def visibleDataFrame(self):
        df = self._displayedDf
        df[mv.Serial] = np.arange(1, len(df) + 1)
        return self._displayedDf

    def build(self, dataFrame):
        self.setDataFrame(dataFrame)
        self.moduleParent.matchingTable.clean()
        # _resizeColumnWidths(self)

    def _rebuild(self):
        self.build(self._dataFrame)

    def clearSelection(self):
        self.moduleParent.matchingTable.clean()
        if self.current:
            self.current.peaks = []
        self.selectionModel().clearSelection()

    def _getSampleSpectraFromSelection(self, selectedObjects=None):
        spectra = {
            mv.Control  : [],
            mv.Target   : [],
            mv.Displacer: [],
            mv.Reference: [],
            }
        selectedSeries = selectedObjects or self.getSelectedObjects() or []
        controlPids = [sel[mv.Control_Pid] for sel in selectedSeries]
        targetPids = [sel[mv.Target_Pid] for sel in selectedSeries]
        displacersPids = [sel[mv.Displacer_Pid] for sel in selectedSeries]
        targets = _getObjectsByPids(self.project, targetPids)
        references = [_getReferencesFromSample(spectrum.sample) for spectrum in targets if spectrum is not None]
        spectra[mv.Reference] = makeIterableList(references)
        spectra[mv.Control] = _getObjectsByPids(self.project, controlPids)
        spectra[mv.Target] = _getObjectsByPids(self.project, targetPids)
        spectra[mv.Displacer] = _getObjectsByPids(self.project, displacersPids)
        return spectra

    #

    def _getMatchingDataForSelection(self, mainData, *args):
        selectedSeries = self.getSelectedObjects() or []
        targetPids = [sel[mv.Target_Pid] for sel in selectedSeries]
        dfs = []
        for pid in targetPids:
            matchingData = hLib._getDFforSpectrumPid(mainData, pid, mv.Target_Pid)
            if matchingData is not None:
                dfs.append(matchingData)
        if len(dfs) > 0:
            matchingDataFrame = pd.concat(dfs)
            return matchingDataFrame

    def selectionCallback(self, *args, **kwargs):
        if self.current:
            self.moduleParent.matchingTable.clean()
        parent = self.moduleParent
        mainData = parent.data
        hitAnalysis = parent.hitAnalysis
        # First apply filter to the main data if required by the settings, so we take only what is needed
        if (hitAnalysis._applyFilters and mv.Matches in hitAnalysis._activeFilters):
            mainData = hitAnalysis.filterBy(mainData, hitAnalysis._matchesFilter.getConditions(),
                                            sortBy=hitAnalysis._matchesFilter.getSorting())
        matchingDataFrame = self._getMatchingDataForSelection(mainData)

        if matchingDataFrame is not None:
            matchingDataFrame = hLib._removePlaceHolders(matchingDataFrame)  #don't include placeholder on GUI
            targetPids = matchingDataFrame[mv.Target_Pid]
            matchingTable = parent.matchingTable
            referencesPids = matchingDataFrame[mv.Reference_Pid].dropna().unique()
            if self.project:
                referencesSpectra = self.project.getObjectsByPids(referencesPids)
                self._displaySpectraOnSelection(referencesSpectra)

            referencesSubstancesPids = matchingDataFrame[mv.Reference_SubstancePid].dropna().unique()
            substancesData = hLib.buildSubstancesDataFrame(matchingDataFrame, referencesSubstancesPids)
            # now apply the filters and update tables if needed
            applyFilter = (mv.Substance in hitAnalysis._activeFilters and hitAnalysis._applyFilters)
            if applyFilter:
                hitFilters = hitAnalysis._substanceFilter.getConditions()
                sortingBy = hitAnalysis._substanceFilter.getSorting()
                maxRows = None  # take all...  self._filterMaxRows
                substancesData = hitAnalysis.filterBy(substancesData, hitFilters, sortBy=sortingBy, maxRow=maxRows)
            reference_SubstancePids = substancesData[mv.Reference_SubstancePid]
            reference_SubstancePids.dropna(inplace=True)
            matchingDataFrame = hLib.getDFforSubstancePids(mainData, reference_SubstancePids.values)
            matchingTable.dataFrame = matchingDataFrame
            parent.hitScatterPlot.dataFrame = substancesData
            parent.hitScatterPlot.updatePlot()
            matchingTable.selectFirstRow()
            parent._lastTablesSelections.update({LastSelectedTargets: targetPids})

    def _selectSamplesForSubstances(self, substances, doCallback=True, ):
        """
        find the sample where the substance belong based on the module.data,
        select the sample in the table  and select the first substance on the matching table.
        :param substances:  pids or objects
        :return:
        """
        pids = []
        for substance in substances:
            if isinstance(substance, str):
                pids.append(substance)
            if isinstance(substance, Substance):
                pids.append(substance.pid)
        df = self.moduleParent.data
        filtered = hLib._getDFforValues(df, pids, mv.Reference_SubstancePid)
        sampleNames = filtered[mv.Sample_Name]
        if len(sampleNames) > 0:
            toSelect = sampleNames.values

            self.selectRowsByValues(values=toSelect, headerName=mv._SaName, doCallback=doCallback)
            matchesTable = self.moduleParent.matchingTable
            matchesTable.selectRowsByValues(values=pids, headerName=mv.Reference_SubstancePid, doCallback=doCallback)

    def _displaySpectraOnSelection(self, referenceSpectra=None):
        if self.project:
            _showSelectedSpectra(self, referencesSpectra=referenceSpectra)

    def _getSpectraFromSelection(self, selectedObjects=None):
        return self._getSampleSpectraFromSelection(selectedObjects)

    def _getSelectedTargetPids(self):
        selectedSeries = self.getSelectedObjects()
        if selectedSeries is not None:
            return [sel[mv.Target_Pid] for sel in selectedSeries]
        return []

    def _getSelectedReferences(self):
        pass

    def actionCallback(self, *args, **kwargs):
        self.selectionCallback()
        # MessageDialog.showNotImplementedMessage()

    def actionCheckBox(self, data):
        state = data.get('checked')
        row = data.get('object')
        pass

    def clean(self):
        self.dataFrame = pd.DataFrame()
        self.moduleParent.matchingTable.clean()

    def _setContextMenu(self, *args, **kwargs):
        """Subclass guiTable to add new items to context menu.
        \Keep *args, **kwargs for back-compatibility
        """
        super()._setContextMenu()

        _actions = self.tableMenu.actions()
        if _actions:
            _topMenuItem = _actions[0]
            _topSeparator = self.tableMenu.insertSeparator(_topMenuItem)
            sa = self.tableMenu.addAction('Open linked spectra on new display',
                                          partial(_openLinkedSpectraOnNewDisplay, self))
            self.tableMenu.insertAction(_topMenuItem, sa)
            _topSeparator = self.tableMenu.insertSeparator(_topMenuItem)

    def deleteObjFromTable(self):

        matchingDataFrame = self._getMatchingDataForSelection(self)
        if len(matchingDataFrame) > 0:
            saNames = matchingDataFrame[mv.Sample_Name].values
            df = hLib._removeRowsByValues(self.moduleParent.data, saNames, mv.Sample_Name)
            self.moduleParent.data = df


class _SingleMatchPeakTable(CustomDataFrameTable):
    """
    Table containing reference/control and target single peak information.
    Scores and values are calculated on the fly from the main dataframe stored in datasets.
    """
    _defaultEditable = False
    className = '_SingleMatchPeakTable'
    OBJECT = 'object'
    TABLE = 'table'

    def __init__(self, parent, moduleParent, **kwds):

        self._columns = self._getColumns()
        super().__init__(parent, columns=self._columns, wordWrap=True, **kwds)
        self.moduleParent = moduleParent
        self._dataFrame = None

        self.setSizePolicy(QtWidgets.QSizePolicy.MinimumExpanding, QtWidgets.QSizePolicy.Expanding)
        self.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        self.setMinimumHeight(100)
        # self.horizontalHeader().setFixedHeight(35)
        self._selectOverride = True
        self._selectionHeader = mv._ID
        self.current = self.moduleParent.current
        self.project = self.moduleParent.project
        self._lastMark = None

    def _getColumns(self):
        """ Make the columns """

        _columnsDefs = {
            }

        _peakPropertiesDefs = {}

        columns = [
            Column(mv._SuName, mv.Reference_SubstanceName, tipText=_makeTT(mv._SuName, ''), columnWidth=100),
            Column(mv._SaName, mv.Sample_Name, tipText=_makeTT(mv._SaName, ''), columnWidth=70),
            Column(mv._PBS, mv.SpectrumHit_PeakScore, tipText=_makeTT(mv._PBS, mv._pbstt), columnWidth=100, format=mv._SCORE_FORM),
            Column(mv._PDS, mv.SpectrumHit_PeakDisplacementScore, tipText=_makeTT(mv._PDS, ''), columnWidth=80, format=mv._SCORE_FORM),
            Column(mv._PMS, mv.Reference_PeakMatchScore, tipText=_makeTT(mv._PMS, ''), columnWidth=60),
            Column(mv._CtrSNR, mv.Control_PeakSNR, tipText=_makeTT(mv._CtrSNR, ''), columnWidth=60, format='%0.2f', ),
            Column(mv._PML, mv.Reference_Flag_Label, tipText=_makeTT(mv._PML, 'Label identifier for the match'), columnWidth=65, ),
            Column(mv._RTDeltaShift, mv.Reference_PeakDeltaShift, tipText=_makeTT(mv._RTDeltaShift, ''), columnWidth=60, format='%0.3f', ),
            Column(mv._AbsRTDeltaShift, mv.Reference_PeakAbsDeltaShift, tipText=_makeTT(mv._AbsRTDeltaShift, ''), columnWidth=60, format='%0.3f', ),
            Column(mv._AbsCTDeltaShift, mv.SpectrumHit_PeakAbsDeltaShift, tipText=_makeTT(mv._AbsCTDeltaShift, ''), columnWidth=60, format='%0.3f', ),
            Column(mv._RefPeakPosition, mv.Reference_PeakPosition, tipText=_makeTT(mv._RefPeakPosition, ''), columnWidth=60, format='%0.3f', ),
            Column(mv._ControlPeakHeight, mv.Control_PeakHeight, tipText=_makeTT(mv._ControlPeakHeight, ''), columnWidth=60, format='%0.3f', isHidden=True),
            Column(mv._TargetPeakHeight, mv.Target_PeakHeight, tipText=_makeTT(mv._TargetPeakHeight, ''), columnWidth=60, format='%0.3f', isHidden=True),
            Column(mv._DisplacerPeakHeight, mv.Displacer_PeakHeight, tipText=_makeTT(mv._DisplacerPeakHeight, ''), columnWidth=60, format='%0.3f', isHidden=True),
            Column(mv.Reference_SubstancePid, mv.Reference_SubstancePid, tipText=_makeTT(mv.Reference_SubstancePid, ''), columnWidth=50, isHidden=True),
            Column(mv.Reference_Pid, mv.Reference_Pid, tipText=_makeTT(mv.Reference_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Control_Pid, mv.Control_Pid, tipText=_makeTT(mv.Control_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Target_Pid, mv.Target_Pid, tipText=_makeTT(mv.Target_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Displacer_Pid, mv.Displacer_Pid, tipText=_makeTT(mv.Displacer_Pid, ''), columnWidth=50, isHidden=True),
            Column(mv.Comment, mv.Reference_Comment, tipText=_makeTT(mv.Comment, ''), columnWidth=50, isHidden=False),
            Column(mv._ID, mv._ID, tipText=_makeTT(mv._ID, ''), columnWidth=50, isHidden=True),
            ]

        return columns

    @property
    def dataFrame(self):
        return self._dataFrame

    @dataFrame.setter
    def dataFrame(self, dataFrame):
        self._dataFrame = dataFrame
        self.build(dataFrame)

    def build(self, dataFrame):
        self.setDataFrame(dataFrame)

    def _rebuild(self):
        self.build(self._dataFrame)

    @property
    def visibleDataFrame(self):
        df = self._displayedDf
        df[mv.Serial] = np.arange(1, len(df) + 1)
        return self._displayedDf

    def isValidValue(self, value):
        import math

        if value is None:
            return False
        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                return False
            else:
                return True
        else:
            return False

    def keyPressEvent(self, event):
        """Handle keyPress events on the table
        """
        super().keyPressEvent(event)
        key = event.key()
        keyChr = None
        flagDict = mv.ReversedHitFlagKeys
        try:
            keyChr = chr(key)
        except:
            return
        flag = flagDict.get(keyChr)
        if flag:
            self._setFlagOnPullDown(flag, doCallback=True)

    def getSelectedMatchingPeaks(self):
        """ Return a list of lists. Each list is a group of matching peaks. """
        _mainData = self.moduleParent.data
        project = self.moduleParent.project
        matchingPeaks = []
        for index in self.getSelectedIDs():
            row = _mainData.getRowByIndex(index)
            values = [row[header] for header in
                      [mv.Reference_PeakPid, mv.Control_PeakPid, mv.Target_PeakPid, mv.Displacer_PeakPid]]
            vv = [x for x in values if isinstance(x, str)]
            peaks = project.getByPids(vv)
            matchingPeaks.append(peaks)
        return matchingPeaks

    def getSelectedMatchingProperty(self, columnHeader=mv._ID):
        selectedSeries = self.getSelectedObjects()
        if selectedSeries is not None:
            return [sel[columnHeader] for sel in selectedSeries]
        return []

    def _setFlagOnPullDown(self, flag, doCallback=False):
        flagPulldown = self.moduleParent.flagPulldown
        if not doCallback:
            with flagPulldown.blockWidgetSignals(recursive=False, additionalWidgets=[flagPulldown]):
                if flag in mv.HitFlags:
                    flagPulldown.select(flag)
                else:
                    flagPulldown.setIndex(0)
        else:
            if flag in mv.HitFlags:
                flagPulldown.select(flag)
            else:
                flagPulldown.setIndex(0)

    def _setCommentOnPullDown(self, comment):
        pulldown = self.moduleParent.matchComment
        with pulldown.blockWidgetSignals(recursive=False, additionalWidgets=[pulldown]):
            if hLib._isNaN(comment):
                pulldown.setIndex(0)
            else:
                pulldown.select(comment)

    def selectionCallback(self, *args, **kwargs):
        _mainData = self.moduleParent.data

        _ids = self.getSelectedMatchingProperty(columnHeader=mv._ID)
        if len(_ids) > 0:
            index = _ids[-1]
            row = _mainData.getRowByIndex(index)
            if row is None:
                return
            values = [row[header] for header in [mv.Reference_PeakPid, mv.Control_PeakPid, mv.Target_PeakPid, mv.Displacer_PeakPid]]
            vv = [x for x in values if isinstance(x, str)]
            peaks = [self.moduleParent.project.getByPid(x) for x in vv]
            self.current.peaks = peaks
            # self.moduleParent.listWidgetPair._addPeaksToList(self.moduleParent.listWidgetPair.leftList, peaks)
            # self.moduleParent.listWidgetPair.leftList.selectItems([x.pid for x in peaks if x is not None])
            ## select the flag on the pulldown
            self._setFlagOnPullDown(row[mv.Reference_Flag_Label])
            self._setCommentOnPullDown(row[mv.Reference_Comment])
            mode = self.moduleParent.viewMode
            if mode == Samples:
                substancePid = row[mv.Reference_SubstancePid]
                self.moduleParent.hitScatterPlot.selectByPids([substancePid])
            if mode == MatchesOnly:
                _showSelectedSpectra(self)
            peaks = [p for p in peaks if isinstance(p, Peak)]
            if len(peaks) > 0:
                self._showPeaksOnStrips(peaks)
                if self.moduleParent.addMarOnSelectionCheckBox.get():
                    self._addMarkAtPeakPosition(peaks[0])  #o should be the ref peak
            # allow only one selection for the moment
            # is it selecting from sample or reference tables:
            if mode == Samples:
                self.moduleParent._lastTablesSelections.update({LastSelectedTargetSingleMatchIDs: [index]})
            else:
                self.moduleParent._lastTablesSelections.update({LastSelectedReferenceSingleMatchIDs: [index]})

    def _getSpectraFromSelection(self, selectedObjects=None):
        """
        Get the spectra object for selected (rows) series on tables
        """
        spectra = {
            mv.Control  : [],
            mv.Target   : [],
            mv.Displacer: [],
            mv.Reference: [],
            }
        if self.project:
            selectedSeries = selectedObjects or self.getSelectedObjects() or []
            referenceSuPids = [sel[mv.Reference_SubstancePid] for sel in selectedSeries]
            controlPids = [sel[mv.Control_Pid] for sel in selectedSeries]
            targetPids = [sel[mv.Target_Pid] for sel in selectedSeries]
            displacerPids = [sel[mv.Displacer_Pid] for sel in selectedSeries]
            referenceSubstances = _getObjectsByPids(self.project, referenceSuPids)
            referencePids = [sel[mv.Reference_Pid] for sel in selectedSeries]
            referenceSuSpectra = [su.referenceSpectra[-1] for su in referenceSubstances if len(su.referenceSpectra) > 0]
            if not referenceSuSpectra:
                referenceSuSpectra = _getObjectsByPids(self.project, referencePids)
            spectra[mv.Reference] = referenceSuSpectra
            spectra[mv.Control] = _getObjectsByPids(self.project, controlPids)
            spectra[mv.Target] = _getObjectsByPids(self.project, targetPids)
            spectra[mv.Displacer] = _getObjectsByPids(self.project, displacerPids)
        return spectra

    def _addMarkAtPeakPosition(self, peak):

        if self._lastMark and not self._lastMark.isDeleted:
            self._lastMark.delete()
        with notificationEchoBlocking():
            if isinstance(peak, Peak):
                c = peak.peakList.spectrum.sliceColour
                strips = self.moduleParent._getStrips()
                for strip in strips:
                    if strip:
                        self._lastMark = strip.mainWindow.newMark(colour=c,
                                                                  positions=peak.position,
                                                                  axisCodes=peak.axisCodes,
                                                                  style='simple',
                                                                  units=(),
                                                                  labels=(peak.peakList.spectrum.name,))
                        break

    def _showPeaksOnStrips(self, peaks):
        strips = self.moduleParent._getStrips()
        for strip in strips:
            if strip:
                try:
                    self.moduleParent._showPeaksOnStrip(strip, peaks)
                except Exception as err:
                    getLogger().warn('Impossible to navigate to peak positions. Error: %s ' % err)

    def clean(self):
        self.dataFrame = pd.DataFrame()
        self.current.peaks = []

    def actionCallback(self, *args, **kwargs):
        self.selectionCallback()
        # MessageDialog.showNotImplementedMessage()

    def actionCheckBox(self, *args):
        MessageDialog.showNotImplementedMessage()

    def _resetLastSelections(self):
        mode = self.moduleParent.viewMode
        if mode == Samples:
            self.moduleParent._lastTablesSelections.update({LastSelectedTargetSingleMatchIDs: []})
        else:
            self.moduleParent._lastTablesSelections.update({LastSelectedReferenceSingleMatchIDs: []})

    def clearSelection(self):
        self.selectionModel().clearSelection()
        if self.current:
            self.current.peaks = []
        self._resetLastSelections()

    def getSelectedIDs(self):
        selectedSeries = self.getSelectedObjects() or []
        _mainData = self.moduleParent.data
        _ids = [sel[mv._ID] for sel in selectedSeries]
        _mainData.set_index(_mainData[mv._ID], inplace=True, drop=False)
        return _ids

    def removeSelectedRows(self):
        """
        remove all matches from the row(s)
        """
        _ids = self.getSelectedIDs()
        _mainData = self.moduleParent.data
        _mainData.set_index(_mainData[mv._ID], inplace=True, drop=False)
        _mainData = _mainData.drop(index=_ids)
        self.moduleParent.data = _mainData
        self.moduleParent.updateAll(updateDeltaShift=False, updateDeltaScores=False)

    # def _setContextMenu(self):
    #     """Subclass guiTable to add new items to context menu
    #     """
    #     super()._setContextMenu()

    def deleteObjFromTable(self):
        self.removeSelectedRows()


class _MatchEditingPopup(CcpnDialog):

    def __init__(self, parent, moduleParent, selectedMatchingPeaks=[], title='Match Editing', **kwds):
        CcpnDialog.__init__(self, parent, setLayout=True, windowTitle=title, **kwds)

        self.moduleParent = moduleParent
        self.mainWindow = moduleParent.mainWindow
        self.current = moduleParent.current
        self.project = moduleParent.project
        self._spectrumGroups = {mv.Reference_: None, mv.Control_: None, mv.Target_: None}
        self.selectedMatchingPeaks = selectedMatchingPeaks
        self._addWidgets()
        self._popupatePeaks(self.selectedMatchingPeaks, self.current.peaks)

    def _addWidgets(self):

        self.listWidgetPair = _ListWidgetPair(self, moduleParent=self.moduleParent, grid=(0, 0), gridSpan=(1, 2))
        self.calculateButtons = ButtonList(self,
                                           texts=['Cancel', 'Ok'],
                                           callbacks=[self.reject, self._ok],
                                           tipTexts=[None, None],
                                           direction='h', hAlign='c',
                                           grid=(1, 1))

    def _popupatePeaks(self, selectedMatchingPeaks, currentPeaks):

        self.listWidgetPair._addPeaksToList(self.listWidgetPair.leftList, selectedMatchingPeaks)
        self.listWidgetPair._addPeaksToList(self.listWidgetPair.rightList, currentPeaks)

    def _ok(self):

        guiModule = self.moduleParent
        if self.current.peaks == self.selectedMatchingPeaks:
            self.accept()
        else:
            if self.current.peaks:
                data = guiModule.hitAnalysis.addNewMatches(self.current.peaks)
                self.data = data
        guiModule.updateAll()
        self.accept()


class _HASpectrumGroupsPopup(CcpnDialog):

    def __init__(self, parent, moduleParent, title='HA SpectrumGroups Setup', **kwds):
        CcpnDialog.__init__(self, parent, setLayout=False, windowTitle=title, **kwds)

        if moduleParent:  #just for testing gui
            self.moduleParent = moduleParent
            self.mainWindow = moduleParent.mainWindow
            self.project = moduleParent.project
        self._spectrumGroups = {mv.Reference_: None, mv.Control_: None, mv.Target_: None}
        self._addWidgets()

    def _addWidgets(self):
        self.calculateButtons = ButtonList(self,
                                           texts=['Cancel', 'Ok'],
                                           callbacks=[self.reject, self._ok],
                                           tipTexts=[None, None],
                                           direction='h', hAlign='c',
                                           grid=(0, 0))

    def _ok(self):
        self.accept()


class SGselectionPulldownWidget(Widget):
    """
    return a dictionary of selected spectrumGroups. Keys > spectrumGroupsLabels
    """

    def __init__(self, parent, spectrumGroupsData, isEditMode=False,
                 mainWindow=None, setLayout=True, maxWidths=(250, 170), **kwds):
        super().__init__(parent=parent, setLayout=setLayout, **kwds)
        self._parent = parent
        self._mainWindow = mainWindow
        self.spectrumGroupsData = spectrumGroupsData  # dataset containing the spectrum group pids
        self.spectrumGroupsLabels = self.spectrumGroupsData.keys()
        self._spectrumGroupsWidgets = {px: None for px in self.spectrumGroupsLabels}
        i = 0
        for l in self._spectrumGroupsWidgets.keys():
            text = l.strip('_Pid').replace('_', ' ')
            w = SpectrumGroupPulldown(self, mainWindow=self._mainWindow,
                                      labelText=text,
                                      showSelectName=True, grid=(i, 0))
            w.setFixedWidths(maxWidths)
            self._spectrumGroupsWidgets.update({l: w})
            i += 1
            if not isEditMode:
                self._guessSelection(w, l)

        if isEditMode:
            self._setFromSpectrumGroupsData()

    def get(self):
        """
        Get the values as a dictionary {SpectrumGroupType : 'pid or empty string' }
        """
        dd = {}
        for p, w in self._spectrumGroupsWidgets.items():
            obj = w.getSelectedObject()
            if obj is not None:
                dd.update({p: obj.pid})
            else:
                dd.update({p: ''})
        return dd

    def _setFromSpectrumGroupsData(self):
        for k, wid in self._spectrumGroupsWidgets.items():
            s = self.spectrumGroupsData.get(k)
            if s is not None:
                wid.pulldownList.select(s)

    def _guessSelection(self, widget, prefix):
        toSelect = None
        sgTexts = widget.pulldownList.texts
        for text in sgTexts:
            prefix = prefix.split('_')[0]
            if prefix.lower() in text.lower():
                toSelect = text
                continue
        if toSelect:
            widget.pulldownList.select(toSelect)


class _SetupNewHAPopup(CcpnDialogMainWidget):

    def __init__(self, parent=None, moduleParent=None,
                 title='Setup New Dataset', dsName=None, spectrumGroupsDict=None,
                 dsNameEditable=True, isEditMode=True, **kwargs):
        CcpnDialogMainWidget.__init__(self, parent, setLayout=True, windowTitle=title, **kwargs)
        self._parent = parent
        self.mainWindow = None
        self.isEditMode = isEditMode
        if moduleParent:
            self.mainWindow = moduleParent.mainWindow
        self.spectrumGroupsData = spectrumGroupsDict
        self._kwargs = {}
        FixedSizes = (200, 170)
        i = 0

        self.dsName = dsName
        self.dsName = EntryCompoundWidget(self.mainWidget, labelText='Dataset Name', entryText=dsName,
                                          editable=dsNameEditable, compoundKwds={}, grid=(i, 0))
        self.dsName.setFixedWidths(FixedSizes)
        i += 1

        self.sgPulldownW = SGselectionPulldownWidget(self.mainWidget, spectrumGroupsData=self.spectrumGroupsData,
                                                     isEditMode=isEditMode,
                                                     mainWindow=self.mainWindow,
                                                     maxWidths=FixedSizes, grid=(i, 0))
        i += 1
        self.addPlaceholders = CheckBoxCompoundWidget(self.mainWidget, labelText='Pre-populate Tables',
                                                      checked=True,
                                                      compoundKwds={'tipText': PlaceHolderTipText},
                                                      tipText=PlaceHolderTipText, grid=(i, 0))
        self.addPlaceholders.setFixedWidths(FixedSizes)
        self.addPlaceholders.setEnabled(False)
        i += 1
        self.setOkButton(callback=self._ok)
        self.setCancelButton(callback=self.reject)
        self.setDefaultButton(CcpnDialogMainWidget.OKBUTTON)

    def _postInit(self):
        # initialise the buttons and dialog size
        super()._postInit()
        self.getButton(self.OKBUTTON).setEnabled(True)

    def _ok(self):
        self._kwargs = {DSName: self.dsName.getText(), mv.AddPlaceholders: self.addPlaceholders.get()}
        sgs = self.sgPulldownW.get()
        self._kwargs.update(**sgs)
        self.accept()
        return self._kwargs


def _setWarningColour(widget, clearWarning=False):
    """ Set a border colour around a widget"""
    styleSheet = widget.styleSheet()
    warningBorder = f'border: 2px solid red; '
    if not styleSheet:
        styleSheet = '{}'
    if clearWarning:  # set  default
        styleSheet = styleSheet.replace(warningBorder, '')
    else:
        styleSheet = styleSheet.replace('}', warningBorder + '}')
    widget.setStyleSheet(styleSheet)


class FilteringWidget(Widget):
    """
    Create filtering widgets from Dict
    """

    def __init__(self, parent, name, conditionDict,
                 mainWindow=None, setLayout=True, callback=None, **kwds):
        super().__init__(parent=parent, setLayout=setLayout, **kwds)
        self._parent = parent
        self._mainWindow = mainWindow
        self._callback = callback  # All  widgets respond to the same callback/event finished

        col = 0
        self.setObjectName(name)
        headerConditionTipText = 'Unselect a condition'
        conditiontipTexts = [headerConditionTipText]
        conditionSymbolsDict = mv.ConditionSymbolsDict
        conditionSymbolsTexts = list(conditionSymbolsDict.keys())
        conditionSymbolsTipTexts = list(conditionSymbolsDict.values())
        conditiontipTexts += conditionSymbolsTipTexts
        self.conditionSymbol1 = PulldownList(self,
                                             texts=conditionSymbolsTexts,
                                             toolTips=conditiontipTexts,
                                             headerText=' ', headerEnabled=True,
                                             callback=self._defaultCallback, grid=(0, col))
        col += 1
        self.conditionValue1 = LineEdit(self, grid=(0, col))
        self.conditionValue1.editingFinished.connect(self._defaultCallback)
        self._defaultPalette = self.conditionValue1.palette()
        col += 1
        self.conditionSymbol2 = PulldownList(self,
                                             texts=conditionSymbolsTexts,
                                             toolTips=conditiontipTexts,
                                             headerText=' ', headerEnabled=True,
                                             callback=self._defaultCallback, grid=(0, col))
        col += 1
        self.conditionValue2 = LineEdit(self, grid=(0, col))
        self.conditionValue2.editingFinished.connect(self._defaultCallback)
        col += 1
        self.conditionWidgets = ((self.conditionSymbol1, self.conditionValue1),
                                 (self.conditionSymbol2, self.conditionValue2),)
        self.setConditions(conditionDict)
        self._validateEntries()

    def _isValidNumber(self, value):
        regex = r"^[+-]?((\d+(\.\d+)?)|(\.\d+))$"
        matches = list(re.finditer(regex, value))
        return len(list(matches)) > 0

    def _validateEntries(self):
        """ Check if symbols and values are in sync or add red border. """
        for _conditionWidgets in self.conditionWidgets:
            symbolWiget, valueWidget = _conditionWidgets
            _setWarningColour(symbolWiget, clearWarning=True)
            _setWarningColour(valueWidget, clearWarning=True)
            valueCount = len(valueWidget.get())
            if symbolWiget.get() not in mv.ConditionSymbolsDict.keys() and valueCount > 0:
                _setWarningColour(symbolWiget)
            if symbolWiget.get() in mv.ConditionSymbolsDict.keys() and valueCount == 0:
                _setWarningColour(valueWidget)
            if valueCount > 0:
                if not self._isValidNumber(valueWidget.get()):
                    _setWarningColour(valueWidget)

    def _defaultCallback(self, *args, **kwargs):

        self._validateEntries()
        if self._callback:
            conditions = self.getConditions()
            self._callback(conditions)
        #   Validate first.
        # There is a condition symbol and a value.

    def setConditions(self, conditionDict):
        """ Populate the widgets from a dict {name:((symbol,value1),(symbol,value2))}"""
        with self.blockWidgetSignals():
            for name, conds in conditionDict.items():
                self.setObjectName(name)
                if len(conds) == 1:  #add an empty one to zip as a pair
                    conds += (('', ''),)
                for _conditionWidgets, condition in zip(self.conditionWidgets, conds):
                    symbol, value = condition
                    symbolWiget, valueWidget = _conditionWidgets
                    if symbol in mv.ConditionSymbolsDict.keys():
                        symbolWiget.select(symbol)
                        symbolWiget.setObjectName(f'{name}_conditionSymbol1')
                        valueWidget.setText(str(value))
                        valueWidget.setObjectName(f'{name}_conditionValue1')

    def getConditions(self):
        """Get the values as a dict. Same format as the input"""
        vals = ()
        for _conditionWidgets in self.conditionWidgets:
            symbolWiget, valueWidget = _conditionWidgets
            symbol = symbolWiget.get()
            value = valueWidget.get()
            if symbol in mv.ConditionSymbolsDict.keys() and len(value) > 0:
                vals += ((symbol, value),)
        return {self.objectName(): vals}


class FilteringGroupWidgetABC(Widget, hLib.FilteringDefinitionsABC):
    """
    A base class for creating the filtering widgets
    """
    Name = 'general'

    def __init__(self, parent, layout, guiRow=0, conditions=None, sorting=None, callback=None, **kwds):
        super().__init__(parent=None, setLayout=False, **kwds)
        self._parent = parent
        self._layout = layout
        self._guiRow = guiRow
        self.conditions = conditions or self.DefaultConditions
        self.sorting = sorting or self.DefaultSorting
        self.conditionsWidgets = {}
        self._callback = callback
        self.setConditions()

    @property
    def ReverseMappingNames(self):
        return {j: i for i, j in self.MappingNames.items()}

    def setConditions(self):
        pw = self._layout
        row = self._guiRow
        row += 1
        for condName, values in self.conditions.items():
            filterLabel = Label(pw, self.MappingNames.get(condName), grid=(row, 0))
            filterWidget = FilteringWidget(pw, condName, {condName: values}, grid=(row, 1), callback=self._callback)
            self.conditionsWidgets[condName] = filterWidget
            row += 1

        self.flagLabel = Label(pw, 'Flag', grid=(row, 0))
        allowedFlags = [''] + list(mv.HitFlags.keys())
        flagSyms = [''] + list(mv.RevStrCondSymDict.keys())
        self.flagFilterWidgetPair = Widget(pw, setLayout=True, grid=(row, 1))
        self.filterFlagsSymbolPulldown = PulldownList(self.flagFilterWidgetPair, texts=flagSyms,
                                                      callback=self._flagFilterCallback,
                                                      objectName=f'flag_cond_sym_{self.Name}',
                                                      grid=(0, 0))
        self.filterFlagsPulldown = PulldownList(self.flagFilterWidgetPair, texts=allowedFlags,
                                                index=0,
                                                objectName=f'flag_cond_value_{self.Name}',
                                                callback=self._flagFilterCallback, grid=(0, 1))
        row += 1

        self.filterSortByLabel = Label(pw, 'Sort By', grid=(row, 0))
        defaultSorting = list(self.sorting.keys())[0]
        defaultSortingAsc = self.sorting.get(defaultSorting)
        useValue = self.MappingNames.get(defaultSorting)
        texts = list(self.ReverseMappingNames.keys())
        index = texts.index(useValue) if useValue in texts else 0
        self.filterSortByPulldown = PulldownList(pw, texts=texts,
                                                 index=index,
                                                 callback=self._callback,
                                                 objectName=f'filter_cond_{self.Name}',
                                                 grid=(row, 1))
        row += 1
        self.filterSortAscendingLabel = Label(pw, 'Ascending Sort', grid=(row, 0))
        self.filterSortAscendingCheckBox = CheckBox(pw, checked=defaultSortingAsc,
                                                    callback=self._callback, grid=(row, 1))
        self._guiRow = row
        self._validateFlagFilter()

    def getConditions(self):
        """Get the values as a dict. Same format as the input"""
        conditions = defaultdict(list)
        for name, filteringWidget in self.conditionsWidgets.items():
            conditionDict = filteringWidget.getConditions()
            conditions.update(conditionDict)
        conditions.update(self._getFlagConditions())
        return conditions

    def getSorting(self):
        """Get the sorting values as dict. {Name:ascending}. If needed can be extended to have multiple sortings"""
        vv = self.filterSortByPulldown.get()
        name = self.ReverseMappingNames.get(vv)
        ascending = self.filterSortAscendingCheckBox.get()
        return {name: ascending}

    def setSortingValue(self, value, ascending):
        """
        Set the sorting pulldown value.
        :param value: str, a condition key
        :return: None
        """
        vv = self.MappingNames.get(value)
        self.filterSortByPulldown.select(vv)
        self.filterSortAscendingCheckBox.set(ascending)

    def getAllValues(self):
        dd = {}
        dd.update(self.getConditions())
        dd.update(self._getFlagConditions())
        dd[self._SORTING] = self.getSorting()
        return dd

    def setAllValues(self, conditions):
        sorting = conditions.pop(self._SORTING, {})
        self.sorting = sorting
        self.conditions = conditions
        ## setup  the general conditions
        for k, v in self.conditionsWidgets.items():
            if k in conditions:
                values = conditions.get(k)
                v.setConditions({k: values})
        ## setup the flags
        flagConds = conditions.get(mv.Reference_Flag_Label, [])
        for flagCond in flagConds:
            if len(flagCond == 2):
                sym, value = flagCond
                self.filterFlagsSymbolPulldown.select(sym)
                self.filterFlagsPulldown.select(value)
                break

        ## setup  the sorting conditions
        for sk, sv in sorting.items():
            self.setSortingValue(sk, ascending=sv)
            break  #only 1 sorting enabled for reducing user setting options

    def _validateFlagFilter(self):
        valid = True
        _setWarningColour(self.filterFlagsSymbolPulldown, clearWarning=True)
        _setWarningColour(self.filterFlagsPulldown, clearWarning=True)

        symbolText = self.filterFlagsSymbolPulldown.get()
        symbol = mv.RevStrCondSymDict.get(symbolText, )
        value = self.filterFlagsPulldown.get()
        if symbol is None and value in mv.HitFlags:
            _setWarningColour(self.filterFlagsSymbolPulldown)
            valid = False
        if symbol is not None and value not in mv.HitFlags:
            _setWarningColour(self.filterFlagsPulldown)
            valid = False
        return valid

    def _flagFilterCallback(self, *args, **kwargs):
        """called from pulldowns. needs args. """
        self._validateFlagFilter()
        if self._callback is not None:
            self._callback()

    def _getFlagConditions(self):
        #first check is a valid entry:
        symbolText = self.filterFlagsSymbolPulldown.get()
        symbol = mv.RevStrCondSymDict.get(symbolText, '')
        value = self.filterFlagsPulldown.get()
        isValid = self._validateFlagFilter()
        condition = {mv.Reference_Flag_Label: (())}
        if isValid:
            condition = {mv.Reference_Flag_Label: ((symbol, value),)}
        return condition

    def _setFlagConditions(self, conds):
        pass

    def _getSaveState(self):
        """
        Internal. Called for saving/restoring the widget state.
        """
        return od(self.getAllValues())

    def _setSavedState(self, value):
        """
        Internal. Called for saving/restoring the widget state.
        """
        return self.setAllValues(value)


class MatchesFilteringGroupWidget(FilteringGroupWidgetABC, hLib.MatchesFilteringDefinition):
    """
    Substance class for creating the filtering widgets
    """
    Name = mv.SingleMatches


class SubstancesFilteringGroupWidget(FilteringGroupWidgetABC, hLib.SubstancesFilteringDefinition):
    """
    Substance class for creating the filtering widgets
    """
    Name = mv.Substances


class SamplesFilteringGroupWidget(FilteringGroupWidgetABC, hLib.SamplesFilteringDefinition):
    """
    Samples class for creating the filtering widgets
    """
    Name = mv.Samples


if __name__ == '__main__':
    from ccpn.ui.gui.widgets.Application import TestApplication


    app = TestApplication()
    popup = _SetupNewHAPopup()
    popup.show()
    popup.raise_()
    if popup.exec_():
        print(popup._kwrgs)
    app.start()
