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
__dateModified__ = "$dateModified: 2024-12-03 00:25:20 +0000 (Tue, December 03, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2017-04-07 10:28:42 +0000 (Fri, April 07, 2017) $"
#=========================================================================================
# Start of code
#=========================================================================================

######## core imports ########

import pandas as pd
import numpy as np
from functools import partial

import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingDataFrames as mdf
from ccpn.util.Logging import getLogger
from ccpn.core.Peak import Peak
from ccpn.core.Sample import Sample
from ccpn.core.Substance import Substance
from ccpn.core.Spectrum import Spectrum
from ccpn.core.DataTable import DataTable
from ccpn.core.lib.Notifiers import Notifier
from ccpn.core.lib.ContextManagers import notificationEchoBlocking
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.Classifier import ClassifiersNames
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
import ccpn.AnalysisScreen.lib.experimentAnalysis.PeakAnalysis as pa
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.HitAnalysisLib as hLib
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.HitAnalysisBase import HitsAnalysis
from ccpn.util.Common import percentage

######## gui/ui imports ########
from PyQt5 import QtCore, QtWidgets
from ccpn.ui.gui.modules.CcpnModule import CcpnModule
from ccpn.ui.gui.widgets.Label import Label, DividerLabel
from ccpn.ui.gui.widgets.LineEdit import LineEdit
from ccpn.ui.gui.widgets.Spinbox import Spinbox
from ccpn.ui.gui.widgets.CheckBox import CheckBox
from ccpn.ui.gui.widgets.CompoundWidgets import ListCompoundWidget, ScientificSpinBoxCompoundWidget
from ccpn.ui.gui.widgets.Frame import Frame, ScrollableFrame
from ccpn.ui.gui.widgets.RadioButtons import RadioButtons, EditableRadioButtons
from ccpn.ui.gui.widgets.PulldownList import PulldownList
from ccpn.ui.gui.widgets.HLine import HLine
from ccpn.ui.gui.widgets.GuiTable import _selectRowsOnTable
from ccpn.ui.gui.widgets.Splitter import Splitter
from ccpn.ui.gui.widgets.ButtonList import ButtonList
from ccpn.ui.gui.widgets.Tabs import Tabs
from ccpn.ui.gui.widgets.Widget import Widget
from ccpn.ui.gui.widgets.DoubleSpinbox import DoubleSpinbox
from ccpn.ui.gui.widgets.Button import Button
from ccpn.ui.gui.widgets.Icon import Icon
from ccpn.ui.gui.widgets import MessageDialog
import ccpn.ui.gui.guiSettings as gs
from ccpn.ui.gui.widgets.FilteringPulldownList import FilteringPulldownList
import ccpn.AnalysisScreen.gui.widgets.HitAnalyisWidgets as _haWidgets
from ccpn.ui.gui.widgets.ScatterPlotWidget import ScatterPlot, _ItemBC, ScatterSymbolsDict
from ccpn.ui.gui.widgets.MessageDialog import showWarning, _stoppableProgressBar, progressManager
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingComments as mc


LASTDISPLAY = 'Last Opened'
NEW = '<New Item...>'
EmptySpace = '< >'
DefaultSigmaThreshould = 3
BackgroundColour = gs.getColours()[gs.CCPNGLWIDGET_HEXBACKGROUND]

SampleViewMode = _haWidgets.Samples
SubstanceViewMode = _haWidgets.Substances
MatchesViewMode = _haWidgets.MatchesOnly
ViewModes = [SubstanceViewMode, SampleViewMode, MatchesViewMode]


#####################################################################
#######################  The main GUI Module ########################
#####################################################################

def _show1DPeaksOnStrip(strip, peaks, extraPpmLimit=0.5, heightFactor=20.0, autoZoom=True):
    """

    Display on strip the given 1D peaks.
    :param strip: the strip obj
    :param peaks: list of Peaks obj
    :param extraPpmLimit: the ppm value to add to the left and right to the center of the strip
    :param heightFactor: the extra % value to add top-bottom of the strip
    :param autoZoom: True to calculate the best zoom fit based on the given peaks height/position

    if autoZoom:
        Known case for Y Limits:
            1)  all positive peaks:
                 yMin = 0
                 yMax = highest peak height + a factor
            2)  all negative peaks:
                 yMin = most negative peak height - a factor
                 yMax = 0
            3)  some positive peaks and some negative peaks:
                 yMin = most negative peak height    - a factor
                 yMax = highest peak height          + a factor
            4)  all peaks are 0 height:
                yMin = -1 std of spectrum SliceData
                yMax =  1 std of spectrum SliceData

        X Limits:
            uses the current strip.zoom routines which are in ppm
            cannot rely on a peak linewidth to set the strip limits (either is None, wrong or not a good enough fit)
            User sets its own left-right limits in ppm in the settings widgets.
            xMin = min(all positions) - ppm factor
            Xmax=  max(all positions) + ppm factor

    if not autozoom, use the classic navigate to position in strip and calculate the width based on the
    seen strip ratio.

    """
    if not peaks: return
    if not strip: return
    peaks = [p for p in peaks
             if isinstance(p, Peak)
             and p.spectrum.dimensionCount == 1
             and p.height is not None]

    heights = np.array([p.height for p in peaks])
    positions = np.array([p.ppmPositions[0] for p in peaks])
    arrPeaks = np.array(peaks)

    if autoZoom:
        if np.all([i > 0 for i in heights]):  ## all positive peaks
            indPeak = np.argmax(heights)
            peak = arrPeaks[indPeak]
            heightPercentValue = percentage(heightFactor, peak.height)
            yMin = 0 - heightPercentValue
            yMax = peak.height + heightPercentValue

        elif np.all([i < 0 for i in heights]):  ## all negative peaks
            indPeak = np.argmin(heights)
            peak = arrPeaks[indPeak]
            heightPercentValue = percentage(heightFactor, abs(peak.height))
            yMin = 0 + heightPercentValue
            yMax = peak.height - heightPercentValue

        elif np.any([i > 0 for i in heights]) and np.any([i < 0 for i in heights]):  ## some neg and positive peaks
            indPosPeak = np.argmax(heights)
            indNegPeak = np.argmin(heights)
            posPeak = arrPeaks[indPosPeak]
            negPeak = arrPeaks[indNegPeak]
            posHeightFactor = percentage(heightFactor, posPeak.height)
            negHeightFactor = percentage(heightFactor, abs(negPeak.height))
            yMin = negPeak.height - posHeightFactor
            yMax = posPeak.height + negHeightFactor

        elif np.sum(heights) == 0:  ## all peaks are 0 in height
            da = peaks[0].spectrum.getSliceData()
            vv = float(np.std(da))
            yMin, yMax = -vv, vv

        else:  # undefined case (to be spotted yet)
            yMin, yMax = np.min(heights), np.max(heights)

        xMin = np.min(positions) - extraPpmLimit
        xMax = np.max(positions) + extraPpmLimit
        xRange = [xMin, xMax]
        yRange = [yMin, yMax]
        strip.zoom(xRange, yRange)

    else:  # default behaviour for navigate to peakPosition
        from ccpn.ui.gui.lib.StripLib import navigateToPositionInStrip, _getCurrentZoomRatio

        widths = _getCurrentZoomRatio(strip.viewRange())
        x = np.mean(positions)
        y = np.mean(heights)
        navigateToPositionInStrip(strip=strip, positions=[x, y], widths=widths)


def _makeSerialisable(obj):
    """
    Recursively converts a dictionary (or other collections) to a serialisable format.
    Non-serialisable elements are converted appropriately.
    """
    if isinstance(obj, dict):
        return {key: _makeSerialisable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_makeSerialisable(item) for item in obj]
    elif isinstance(obj, set):  # Convert sets to lists
        return list(obj)
    else:
        try:
            # Try serialisation to check if the object is serialisable
            import json
            json.dumps(obj)
            return obj
        except (TypeError, ValueError):
            # Replace non-serialisable types with a string representation
            return str(obj)

class HitsAnalysisGuiModule(CcpnModule):
    includeSettingsWidget = True
    maxSettingsState = 2
    settingsPosition = 'left'
    className = 'HitAnalysis'
    _viewMode = None
    _lastTablesSelections = {
        _haWidgets.LastSelectedReferences             : [],
        _haWidgets.LastSelectedTargets                : [],
        _haWidgets.LastSelectedReferenceSingleMatchIDs: [],
        _haWidgets.LastSelectedTargetSingleMatchIDs   : []
        }

    def __init__(self, mainWindow, name='Hit Analysis (beta)', **kwds):
        super().__init__(mainWindow=mainWindow, name=name)
        self.project = None
        self.mainWindow = None
        self.application = None
        self.current = None
        if mainWindow:
            self.mainWindow = mainWindow
            self.project = self.mainWindow.project
            self.application = self.mainWindow.application
            self.preferences = self.application.preferences
            self.current = self.application.current
            self._notifierHandler = _NotifierHandler(guiModule=self)
        ## link to the Non-gui part
        self.hitAnalysis = HitsAnalysis(project=self.project)
        self.hitAnalysis.settingsChanged.register(self.updateAll)
        self.hitAnalysis.settingsChanged.setSilentCallback(self._silentCallback)
        ## Filters
        self._filterMaxRows = 30
        self._substanceFilterWidget = None
        self._sampleFilterWidget = None
        self._matchesFilterWidget = None

        self._updateSilent = True
        self.updatesOnPeakChanged = False
        self._peaksChangedQueue = set()  #temp store any peaks that have been changed but not refrashed on table
        self._dataTable = None
        self._createMainWidgets()
        self._createSettingsWidgets()

        self._lastUpdateIcon = None
        # self._initHitAnalysisSettings()
        if self.project:
            self._updateDataSetPulldown()
        self._updateSilent = False
        self._setIconUpdatesDone()
        ## Remember last Table selections
        self._updateDataTableMetaDataOnSettingsChanged()


    @property
    @hLib._setDataFrameType(mdf.PeakMatches1D)
    def data(self):
        return self.hitAnalysis.data

    @data.setter
    def data(self, dataFrame):
        """
        :param dataFrame: Main PeakMatchs1D dataframe containing all information about the screening
        sets data, and starts the (re)population of widgets.
        """
        self._setData(dataFrame, updateDeltaShift=True, updateDeltaScores=True, updateDisplacementScores=True)

    def _setData(self, dataFrame, updateDeltaShift=True, updateDeltaScores=True, updateDisplacementScores=True):
        """ Alternative way to set the data, but with the option for updates"""
        self.hitAnalysis.data = dataFrame
        hLib._updateDataTableFrame(self._dataTable, dataFrame)  # update dataTable object
        self.updateAll(saveToDataTable=False,  # already done
                       updateDeltaShift=updateDeltaShift,
                       updateDeltaScores=updateDeltaScores,
                       updateDisplacementScores=updateDisplacementScores)

    def getSubstancesData(self):
        substancesData = self.hitAnalysis.substancesData
        return substancesData

    def getMatchesDataForPids(self, substancesPids):
        """Get the dataframe containing the matches for selected substances pids.  """
        df = self.data
        hitAnalysis = self.hitAnalysis
        if hitAnalysis._applyFilters and mv.Matches in hitAnalysis._activeFilters:
            df = hitAnalysis.filterBy(df, hitAnalysis._matchesFilter.getConditions(),
                                      sortBy=hitAnalysis._matchesFilter.getSorting())
        matchesData = hLib.getDFforSubstancePids(df, substancesPids)
        return matchesData

    def getSamplesData(self):

        sampleData = self.hitAnalysis.samplesData
        if sampleData.empty:
            return sampleData

        substancesData = self.getSubstancesData()
        if substancesData.empty:
            return sampleData

        sd = substancesData.groupby(by=mv.Target_Pid)[mv.Reference_SubstanceName].count()
        counts = sd.reindex(sampleData.index).values
        sampleData[mv.Substance_Count] = counts

        return sampleData

    @property
    def spectrumGroupsData(self):
        return self.hitAnalysis.spectrumGroupsData

    @property
    def viewMode(self):
        return self._viewMode

    @viewMode.setter
    def viewMode(self, value):
        if value not in ViewModes:
            raise ValueError(f'View mode not allowed. Use one of {ViewModes}')
        self._viewMode = value
        # update graphics
        self._displayTableByMode(value)


    def updateAll(self, saveToDataTable=True, updateDeltaShift=True, updateDeltaScores=True, updateDisplacementScores=True, *args, **kwargs):
        """ Update all widgets in the module. Also called by notifiers"""
        with progressManager(self, f'{self.className} is updating its data. Please wait...'):
            if self.data is not None:
                if self.data.empty:
                    return
                if saveToDataTable:
                    hLib._updateDataTableFrame(self._dataTable, self.data)

                if not self._updateSilent:
                    if len(self._peaksChangedQueue) > 0:
                        _NotifierHandler._applyChangesToQueue(self)
                    if updateDeltaShift:
                        self.hitAnalysis.updateDeltaShifts()
                    if updateDeltaScores:
                        self.hitAnalysis.updateSignalChangeScores()
                    if updateDisplacementScores:
                        self.hitAnalysis.updateDisplacementScores()
                    viewMode = self.tableModeRadioButtons.getSelectedText()
                    if viewMode == _haWidgets.Samples:
                        self._buildSampleTable()
                    if viewMode == _haWidgets.Substances:
                        self._buildSubstancesTable()

                    self._displayTableByMode(viewMode, rebuild=True)
                    # self.updateHitScatterPlot()
                    self._setIconUpdatesDone()
                    self._peaksChangedQueue = set()
                    self.hitAnalysis._clearSettingsChangedQueue()

    def _addNewMatches(self, peaks=None):
        selectedMatchingPeaks = self.matchingTable.getSelectedMatchingPeaks()
        if len(selectedMatchingPeaks) > 0:
            selectedMatchingPeaks = selectedMatchingPeaks[0]
        popup = _haWidgets._MatchEditingPopup(self, moduleParent=self, selectedMatchingPeaks=selectedMatchingPeaks)
        popup.exec_()

    def _removeMatches(self, *args):
        self.matchingTable.removeSelectedRows()

    def _calculateSpectralSimilaritiesCallback(self):
        limits = None # can be added as an option as some point!
        df = self.hitAnalysis.calculateSpectralSimilarities()
        self.data = df

    def _exportRawData(self, path='~/table.xlsx'):
        from ccpn.ui.gui.widgets.GuiTable import exportTableDialog

        exportTableDialog(self.data, path=path)

    #################################################################
    #####################      Widgets    ###########################
    #################################################################

    def _createMainWidgets(self):

        self.hPlotsTableSplitter = Splitter(collapsible=True)  # Horizontal
        self.vBarTableSplitter = Splitter(horizontal=False, collapsible=True)  # Vertical
        self.hPlotsTableSplitter.setHandleWidth(8)
        self.vBarTableSplitter.setHandleWidth(8)

        self.toolBarFrame = Frame(self.mainWidget, setLayout=True, grid=(0, 0))
        self._mainFrame = ScrollableFrame(self.mainWidget, setLayout=True, grid=(1, 0))

        #### top left widgets
        self.topLeftFrame = Frame(self._mainFrame, setLayout=True)
        #### top right widgets
        self.topRighTabtwidget = Tabs(self._mainFrame, setLayout=True)
        self.tabOneFrame = Frame(self._mainFrame, setLayout=True)
        self.topRighTabtwidget.addTab(self.tabOneFrame, 'Scores')
        self.tabThreeFrame = Frame(self._mainFrame, setLayout=True)
        self.topRighTabtwidget.addTab(self.tabThreeFrame, _haWidgets.OtherPlots)
        ##### bottom  widgets
        self.bottomFrame = Frame(self._mainFrame, setLayout=True)
        self.bottomLeftFrame = Frame(self.bottomFrame, setLayout=True, grid=(0, 0))
        self.bottomRightFrame = Frame(self.bottomFrame, setLayout=True, grid=(0, 1))

        ##### add frames to splitters. Line ordering is crucial!
        self.hPlotsTableSplitter.addWidget(self.topLeftFrame)
        self.hPlotsTableSplitter.addWidget(self.topRighTabtwidget)
        self.vBarTableSplitter.addWidget(self.hPlotsTableSplitter)  # must keep this order
        self.vBarTableSplitter.addWidget(self.bottomFrame)
        self._mainFrame.getLayout().addWidget(self.vBarTableSplitter)

        ##### set the alignments etc
        self._addMainWidgets()
        self._mainFrame.setContentsMargins(5, 5, 5, 5)  # l,t,r,b
        self.toolBarFrame.setContentsMargins(0, 5, 0, 0)  # l,t,r,b
        self._mainFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self.topLeftFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self.bottomLeftFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self.bottomRightFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self.bottomRightFrame.setMaximumWidth(200)
        self._mainFrame.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self._mainFrame.setMinimumSize(700, 250)

    def _createSettingsWidgets(self):
        self.settingsWidget.setContentsMargins(5, 5, 5, 5)
        self.settingsTabWidget = Tabs(self.settingsWidget, setLayout=True, grid=(0, 0))
        ## 1 Tab
        self.calculationFrame = Frame(self.settingsWidget, setLayout=True)
        self.calculationFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self.settingsTabWidget.addTab(self.calculationFrame, 'Calculation')
        self._setCalculationWidgets(self.calculationFrame)

        ## 2 Tab
        self.matchingFrame = Frame(self.settingsWidget, setLayout=True)
        self.matchingFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self.settingsTabWidget.addTab(self.matchingFrame, 'Matching')
        self._setMatchingScoreWidgets(self.matchingFrame)

        ## 3 Tab
        self.settingsGuiFrame = Frame(self.settingsWidget, setLayout=True)
        self.settingsTabWidget.addTab(self.settingsGuiFrame, 'Appearance')
        self.settingsGuiFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self._setSettingsGuiWidgets(self.settingsGuiFrame)

        ## 4 Tab
        self.filterGuiFrame = Frame(self.settingsWidget, setLayout=True)
        self.settingsTabWidget.addTab(self.filterGuiFrame, 'Filters')
        self.filterGuiFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self._setFilterGuiWidgets(self.filterGuiFrame)

    def _addMainWidgets(self):
        self.topLeftSubFrame = Frame(self.topLeftFrame, setLayout=True, grid=(0, 0))
        self.topLeftSubFrameTable = Frame(self.topLeftFrame, setLayout=True, grid=(1, 0))
        fv = 0
        self.runLabel = Label(self.toolBarFrame, text='DataTable:', vAlign='l', grid=(0, fv))
        fv += 1
        self._dataTablePulldown = PulldownList(parent=self.toolBarFrame,
                                               callback=self._setDataFromPulldown,
                                               grid=(0, fv))
        fv += 1
        _dividerLabel = DividerLabel(self.toolBarFrame, grid=(0, fv))
        fv += 1
        self.viewModeLabel = Label(self.toolBarFrame, text='View:', vAlign='l', grid=(0, fv))
        fv += 1
        objectNames = ['view_' + x for x in ViewModes]
        self.tableModeRadioButtons = RadioButtons(parent=self.toolBarFrame,
                                                  texts=ViewModes,
                                                  selectedInd=1,
                                                  callback=self._viewModeChanged,
                                                  squared=True,
                                                  objectName='tableMode',
                                                  objectNames=objectNames,
                                                  grid=(0, fv))

        fv += 1
        _dividerLabel = DividerLabel(self.toolBarFrame, grid=(0, fv))
        fv += 1
        self.filterButton = Button(parent=self.toolBarFrame,
                                   # text='Filters',
                                   icon=Icon('icons/filter'),
                                   tipText='Apply filters as defined in settings',
                                   toggle=True,
                                   callback=self._filterModeChanged,
                                   objectName='filterMode',
                                   hAlign='c',
                                   grid=(0, fv))
        self.filterButton.setSelected(self.hitAnalysis._applyFilters)
        fv += 1
        self.updateButton = Button(parent=self.toolBarFrame,
                                   text='',
                                   tipText='Update all data and GUI',
                                   icon=Icon('icons/update'),
                                   callback=self.updateAll,
                                   # margins=[10, 1, 10, 1],
                                   hAlign='c',
                                   grid=(0, fv))
        self.updateButton.setFixedHeight(25)
        self.updateButton.setFixedWidth(25)
        self.filterButton.setFixedHeight(25)
        self.filterButton.setFixedWidth(25)

        self.toolBarFrame.getLayout().setAlignment(QtCore.Qt.AlignLeft)
        self.toolBarFrame.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Minimum)
        self.substanceTable = _haWidgets._SubstanceTable(self.topLeftSubFrameTable, mainWindow=self.mainWindow,
                                                         dataFrame=pd.DataFrame(), moduleParent=self, grid=(0, 0))
        self.sampleTable = _haWidgets._SampleTable(self.topLeftSubFrameTable,
                                                  moduleParent=self,
                                                   grid=(0, 0))
        self._setupPlotWidgets()
        self.bottomLeftSubFrame = Frame(self.bottomLeftFrame, setLayout=True, grid=(0, 0))
        self.bottomLeftSubFrameTable = Frame(self.bottomLeftFrame, setLayout=True, grid=(1, 0))
        self.matchesEditPanelLabel = Label(self.bottomLeftSubFrame, text='Peak Binding Scores', hAlign='l', grid=(0, 0))

        self.bottomLeftSubFrame.getLayout().setColumnStretch(1, 3)
        self.matchesEditPanelButton = Button(self.bottomLeftSubFrame, text='',
                                             icon=Icon('icons/editing'), toggle=True,
                                             tipText='Toggle Editing Panel',
                                             callback=self._showMatchesEditPanel, grid=(0, 2))
        self.matchesEditPanelButton.setMaximumWidth(25)
        self.matchesEditPanelButton.setMaximumHeight(25)
        self._showMatchesEditPanel()
        self.bottomLeftSubFrame.getLayout().setAlignment(QtCore.Qt.AlignLeft)
        self.bottomLeftSubFrame.getLayout().setContentsMargins(0, 1, 1, 1)

        self.matchingTable = _haWidgets._SingleMatchPeakTable(self.bottomLeftSubFrameTable, mainWindow=self.mainWindow,
                                                              dataFrame=pd.DataFrame(), moduleParent=self, grid=(0, 0))
        self._selectDefaultFirstRow = True  # select the first row on matching table as default

        #### Edit Panel
        erow = 0
        self.editingLabel = Label(self.bottomRightFrame, 'Edit Panel', grid=(erow, 0))
        erow += 1
        self.matchingTableButtons = ButtonList(self.bottomRightFrame, texts=['New/Edit Match...'],
                                               tipTexts=['Create or edit matches from selected peaks'],
                                               callbacks=[self._addNewMatches],
                                               grid=(erow, 0))
        erow += 1
        self.deleteMatchButton = ButtonList(self.bottomRightFrame, texts=['Delete Match'],
                                            tipTexts=['Delete Match from table. (Warning: Cannot be undone)'],
                                            callbacks=[self._removeMatches, ],
                                            grid=(erow, 0))
        erow += 1
        self.flagPulldown = PulldownList(self.bottomRightFrame,
                                         callback=self._flagMenuCallback,
                                         grid=(erow, 0))
        flagData = []
        flagIcons = []
        toolTips = []

        _GUIFLAGS = []
        for flag, colour in mv.HitFlags.items():
            shortcut = mv.HitFlagKeys.get(flag)
            toolTip = f'Select to set item(s) as {flag}; or use shortcut: ALT+{shortcut}' if shortcut else flag
            flagIcon = Icon(color=colour)
            flagData.append(flag)
            toolTips.append(toolTip)
            flagIcons.append(flagIcon)
        flagData += [mv.REMOVEFLAG]
        flagIcons += [None]
        toolTips += ['Remove existing flags']
        self.flagPulldown.setData(texts=flagData, icons=flagIcons, headerText='< Select Flag >', headerEnabled=True)
        self.flagPulldown.setToolTips(['']+toolTips)
        erow += 1
        self.matchComment = FilteringPulldownList(self.bottomRightFrame, texts=mc.MatchingComments,
                                                  callback=self._commentCallback,
                                                  backgroundText='Type/Select Comment', grid=(erow, 0))
        # PredefinedComments
        erow += 1

        self.viewMode = self.tableModeRadioButtons.getSelectedText()

    def _setupPlotWidgets(self):

        self.hitScatterPlot = _haWidgets._HitScatterPlot(parent=self.tabOneFrame, moduleParent=self,
                                                         application=self.application,
                                                         dataFrame=pd.DataFrame(), grid=(0, 0))
        self.otherPlotsWidget = _haWidgets._ExtraPlots(self.tabThreeFrame, moduleParent=self, grid=(0, 0))
        self.topRighTabtwidget.tabBarClicked.connect(self._tabClicked)

    def _setSettingsGuiWidgets(self, pw):
        row = 0
        self.displayLabel = Label(pw, 'Show on display(s)', grid=(row, 0))
        self.displaysWidget = ListCompoundWidget(pw,
                                                 grid=(row, 1), vAlign='top', hAlign='left',
                                                 vPolicy='minimum', orientation='top',
                                                 labelText='',  # don't use this label, offsets the layout
                                                 tipText='SpectrumDisplay modules to respond to double-click',
                                                 texts=[LASTDISPLAY],  # + [display.pid for display in
                                                 # self.application.ui.mainWindow.spectrumDisplays],
                                                 defaults=[LASTDISPLAY]
                                                 )
        self.displaysWidget.setMaximumHeight(100)
        self.displaysWidget.setPreSelect(self._fillDisplayWidget)
        row += 1
        self.showMultiSelectedSpectraLabel = Label(pw, 'Show all Spectra on multi-selection',
                                                   tipText='Show all Spectra when selecting multiple Substances.', grid=(row, 0))
        self._showMultiSelectedSpectraCheckBox = CheckBox(pw, checked=False, grid=(row, 1))
        row += 1
        self.displayControlSpectraLabel = Label(pw, 'Show Control Spectra on selection', grid=(row, 0))
        self._displayControlSpectraCheckBox = CheckBox(pw, checked=True, grid=(row, 1))
        row += 1
        self._addUnmatchedPeaks = Label(pw, 'Show unmatched reference peaks', grid=(row, 0))
        self._addUnmatchedPeaksCheckBox = CheckBox(pw, checked=False, callback=self.substanceTable._addunMatchedPeaks, grid=(row, 1))
        row += 1
        self.stackSpectraLabel = Label(pw, 'Stack Spectra', grid=(row, 0))
        self.stackSpectraCheckBox = CheckBox(pw, checked=False, callback=self._setStackModeCallback, grid=(row, 1))
        row += 1
        self.autoZoomPeaksLabel = Label(pw, 'Auto-zoom on selected Peaks', grid=(row, 0))
        self.autoZoomPeaksCheckBox = CheckBox(pw, checked=True, callback=self._setStackModeCallback, grid=(row, 1))
        row += 1
        self.xWidthLabel = Label(pw, 'Auto-zoom window limits', grid=(row, 0))
        self.xZoomWidthFrame = Frame(pw, setLayout=True, grid=(row, 1))
        zoomGrid = 0
        self.xZoomWidthWidget = ScientificSpinBoxCompoundWidget(self.xZoomWidthFrame,
                                                                labelText='X width (ppm)', value=0.5,
                                                                minimum=0, maximum=10,
                                                                grid=(zoomGrid, 0))
        zoomGrid += 1
        self.yZoomWidthWidget = ScientificSpinBoxCompoundWidget(self.xZoomWidthFrame,
                                                                labelText='Y height factor (%)', value=20,
                                                                tipText='Show a window using the peak height plus a defined (%) factor',
                                                                minimum=0, maximum=100,
                                                                grid=(zoomGrid, 0))
        zoomGrid += 1
        self.setZoomWidgetsButton = Button(self.xZoomWidthFrame, 'Set from selected strip',
                                           callback=self._setZoomPeakWidgetFromStrip, grid=(zoomGrid, 0))

        row += 1
        self.addMarkLabel = Label(pw, 'Add mark on selection', tipText='Add mark at the reference peak position',
                                  grid=(row, 0))
        self.addMarOnSelectionCheckBox = CheckBox(pw, checked=True, callback=self._addMarkSelectionCallback, grid=(row, 1))
        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.update1Label = Label(pw, 'Auto-Update on setting(s) changed', grid=(row, 0))
        self.updateOnSettingsChangeCheckBox = CheckBox(pw, checked=True, callback=self._setEnabledUpdatesOnSettingChanged, grid=(row, 1))
        row += 1
        self.update2Label = Label(pw, 'Auto-Update on peak(s) changed', grid=(row, 0))
        self.updateOnPeakChangeCheckBox = CheckBox(pw, checked=self.updatesOnPeakChanged,
                                                   callback=self._setEnabledUpdatesOnPeakChanged, grid=(row, 1))
        row += 1
        self.update3Label = Label(pw, 'Auto-Update matching score', grid=(row, 0))
        self.updateMatchingCheckBox = CheckBox(pw, checked=True, grid=(row, 1))
        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        ## tables
        # toggle peaks table

        ## Plots
        self.plotLimitsXLabel = Label(pw, 'Apply Zoom limit', grid=(row, 0))
        self.plotLimitXsCheckBox = CheckBox(pw, checked=True, callback=self.hitScatterPlot.constrainPlot, grid=(row, 1))

        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.RoiLabel = Label(pw, 'Roi Limits', grid=(row, 0))
        self.roiLimits = _haWidgets._ROILimits(pw, moduleParent=self, grid=(row, 1))
        self.hitScatterPlot.roiItem.sigRegionChangeFinished.connect(self.roiLimits._roiMovedCallback)
        row += 1
        self.roiLinkLabel = Label(pw, 'Link Roi with selection box', grid=(row, 0))
        self.roiLink = CheckBox(pw, checked=True, callback=self.hitScatterPlot._setLinkRoiCallback, grid=(row, 1))
        self.hitScatterPlot._setLinkRoiCallback(self.roiLink.get())
        row += 1
        self.roiColourBoxLabel = Label(pw, text='ROI line colour', grid=(row, 0))
        self.roiColourBox = PulldownList(pw, callback=self.hitScatterPlot._changeROILineColour, grid=(row, 1))
        self.hitScatterPlot._changeROILineColour('purple')
        self.roiColourBox.setPulldownColour(selectColour='purple')
        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.pointColourLabel = Label(pw, text='Scatter point colour', grid=(row, 0))
        self.pointColourBox = PulldownList(pw, callback=self.hitScatterPlot._changePointColour, grid=(row, 1))
        self.pointColourBox.setPulldownColour(selectColour='red')
        row += 1
        self.pointSizeLabel = Label(pw, text='Scatter point size', grid=(row, 0))
        self.pointSizeBox = DoubleSpinbox(pw, value=self.hitScatterPlot.pointSize,
                                          min=1, max=30, step=1,
                                          callback=self.hitScatterPlot._changePointSize, grid=(row, 1))
        row += 1
        self.pointSymbolLabel = Label(pw, text='Scatter point Symbol', grid=(row, 0))
        self.pointSymbolBox = PulldownList(pw, callback=self.hitScatterPlot._changePointSymbol, grid=(row, 1))
        icons = [Icon(x.get('icon')) for x in ScatterSymbolsDict.values()]
        self.pointSymbolBox.setData(texts=list(ScatterSymbolsDict.keys()), icons=icons)
        row += 1

    def _setCalculationWidgets(self, pw):
        row = 0
        self.calculationModeLabel = Label(pw, 'Mode', grid=(row, 0))
        texts = [mv.Height, mv.LW, mv.Volume]
        objectNames = ['calculationMode_' + x for x in texts]
        # TODO set initial values from self.hitAnalysis
        self.calculationModeOptions = EditableRadioButtons(pw, selectedInd=0, texts=texts,
                                                           direction='v',
                                                           callback=partial(self._haSettingsChanged, mv.CalculationMode),
                                                           objectName='calculationMode',
                                                           objectNames=objectNames,
                                                           grid=(row, 1))
        self.calculationModeOptions.set(self.hitAnalysis.calculationMode, silent=True)
        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  #colour=getColours()[DIVIDER],
        row += 1
        self.calculationEngineLabel = Label(pw, 'Engine', grid=(row, 0))
        texts = list(pa.EngineNamesDict.keys()) + ['']
        objectNames = ['calculationEngine_' + x for x in list(pa.EngineNamesDict.keys())] + ['CalculationEngine_user_']
        tipTexts = list(map(lambda e: e.Description + ' \n' + e.Info, list(pa.EngineNamesDict.values())))
        self.calculationEngineOptions = EditableRadioButtons(pw,
                                                             texts=texts,
                                                             tipTexts=tipTexts + ['User Defined'],
                                                             backgroundTexts=[''] * len(pa.EngineNamesDict) + ['abs(V1)/abs(V2)'],
                                                             editables=[''] * len(pa.EngineNamesDict) + [True],
                                                             selectedInd=1,
                                                             direction='v',
                                                             objectName='calculationEngine',
                                                             objectNames=objectNames,
                                                             callback=partial(self._haSettingsChanged, mv.CalculationEngine),
                                                             grid=(row, 1))
        row += 1
        self.calculationEngineOptions.set(self.hitAnalysis.calculationEngine, silent=True)
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.displacementEngine = Label(pw, 'Displacement Engine', grid=(row, 0))
        tipTexts = list(map(lambda e: e.Description + ' \n' + e.Info, list(pa.DisplacementEngineNamesDict.values())))
        texts = list(pa.DisplacementEngineNamesDict.keys()) + ['']
        objectNames = ['displacementEngine_' + x for x in list(pa.DisplacementEngineNamesDict.keys())] + ['DisplacementEngine_user_']
        self.displacementEngineOptions = EditableRadioButtons(pw, texts=texts,
                                                              tipTexts=tipTexts + ['User Defined'],
                                                              backgroundTexts=['', 'v1/(V2+V3)'],
                                                              editables=[False, True],
                                                              selectedInd=0,
                                                              direction='v',
                                                              objectName='displacementEngine',
                                                              objectNames=objectNames,
                                                              callback=partial(self._haSettingsChanged, mv.DisplacementEngine),
                                                              grid=(row, 1))

        row += 1
        self.displacementEngineOptions.set(self.hitAnalysis.displacementEngine, silent=True)
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.totalScoreLabel = Label(pw, 'Total Score', grid=(row, 0))
        texts = mv.CalcOptions
        objectNames = ['totalScore_' + x for x in texts]
        self.totalScoreOptions = EditableRadioButtons(pw, texts=texts,
                                                      # tipTexts='Use one of these options to calculate the total reference score from individual control-target peak score.\ncontrol-target peak score calculated as above.'
                                                      selectedInd=1,
                                                      callback=partial(self._haSettingsChanged, mv.TotalScoreEngine),
                                                      objectName='totalScoreMode',
                                                      objectNames=objectNames,
                                                      direction='v', grid=(row, 1))
        row += 1
        self.totalScoreOptions.set(self.hitAnalysis.totalScoreEngine, silent=True)
        self.scaleLabel = Label(pw, 'Scale Score (0-1)', grid=(row, 0))
        self.scaleTotScore = CheckBox(pw, checked=False,
                                      callback=partial(self._haSettingsChanged, mv.ScaleDeltaScore), grid=(row, 1))
        row += 1
        self.scaleTotScore.set(self.hitAnalysis.scaleDeltaScore)
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.relativeSNRLabel = Label(pw, 'Relative SNR', grid=(row, 0))
        texts = mv.CalcSNROptions
        objectNames = ['relativeSNR_' + x for x in texts]
        self.relativeSNROptions = EditableRadioButtons(pw, texts=mv.CalcSNROptions,
                                                       # tipTexts=_haWidgets.RelativeNoiseTipText,
                                                       selectedInd=-1,
                                                       callback=partial(self._haSettingsChanged, mv.RelativeSNRatioEngine),
                                                       objectName='relativeSNRmode',
                                                       objectNames=objectNames,
                                                       direction='v', grid=(row, 1))
        self.relativeSNROptions.set(self.hitAnalysis.relativeSNRatioEngine, silent=True)
        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.calculateSpectralSimLabel = Label(pw, 'Spectral Similarities', grid=(row, 0))
        self.calculateSpectralSimButton = Button(pw, 'Calculate',
                                           callback=self._calculateSpectralSimilaritiesCallback, grid=(row, 1))

    def _setMatchingScoreWidgets(self, pw):

        row = 0
        self.matchingEngineLabel = Label(pw, 'Engine', grid=(row, 0))
        self.matchingEngineOptions = EditableRadioButtons(pw, texts=list(ClassifiersNames.keys()),
                                                          direction='v',
                                                          objectNames=['matchEngine_' + x for x in list(ClassifiersNames.keys())],
                                                          objectName='matchingEngineMode',
                                                          callback=None, grid=(row, 1))
        self.matchingEngineOptions.setEnabled(False)  #tobe enabled
        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.totalMatchingScoreLabel = Label(pw, 'Total Score', grid=(row, 0))
        self.totalMatchingScoreOptions = EditableRadioButtons(pw, texts=mv.CalcMatchingOptions, selectedInd=None,
                                                              direction='v',
                                                              objectName='totalMatchingScoreMode',
                                                              objectNames=['totMatchMode_' + x for x in mv.CalcMatchingOptions],
                                                              callback=partial(self._haSettingsChanged, mv.TotalMatchingScoreEngine),
                                                              grid=(row, 1))
        row += 1
        self.selectTrainingSetLabel = Label(pw, 'TrainingSet', grid=(row, 0))
        self.selectTrainingSetButton = Button(pw, 'Select ...', grid=(row, 1))
        self.selectTrainingSetButton.setEnabled(False)
        row += 1
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.selectSpectrumGroupsLabel = Label(pw, 'SpectrumGroups for DataTable', grid=(row, 0))
        self.selectSpectrumGroupsButton = Button(pw, 'Edit...', callback=self._showEditSpGroups, grid=(row, 1))
        row += 1
        self.recalculateMatchingScoreLabel = Label(pw, 'recalculate Matching Scores', grid=(row, 0))
        self.recalculateMatchingScoreButton = Button(pw, 'Calculate', callback=self._recalculateMatchingScore, grid=(row, 1))
        row += 1

    def _setFilterGuiWidgets(self, pw):

        row = 0
        self.filterMaxRowsLabel = Label(pw, 'Show top', grid=(row, 0))
        self.filterMaxRowsValue = Spinbox(pw, value=self._filterMaxRows, min=1, max=2147483646,
                                          callback=self._setFilterMaxRow, grid=(row, 1))
        row += 1

        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.filterMatchesLabel = Label(pw, 'Matches', grid=(row, 0))
        self.filterMatchesCheckBox = CheckBox(pw, checked=mv.Matches in self.hitAnalysis._activeFilters,
                                              callback=partial(self._setFilterType, mv.Matches), grid=(row, 1))
        row += 1
        self._matchesFilterWidget = _haWidgets.MatchesFilteringGroupWidget(self, layout=pw, guiRow=row,
                                                                           callback=self._filterChanged)
        self.hitAnalysis._matchesFilter = self._matchesFilterWidget
        row += self._matchesFilterWidget._guiRow

        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.filterSubstanceLabel = Label(pw, 'Substances', grid=(row, 0))
        self.filterSubstancesCheckBox = CheckBox(pw, checked=mv.Substance in self.hitAnalysis._activeFilters,
                                                 callback=partial(self._setFilterType, mv.Substance), grid=(row, 1))
        row += 1
        self._substanceFilterWidget = _haWidgets.SubstancesFilteringGroupWidget(self, layout=pw, guiRow=row, callback=self._filterChanged)
        self.hitAnalysis._substanceFilter = self._substanceFilterWidget
        row += self._substanceFilterWidget._guiRow
        HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],
        row += 1
        self.filterSamplesLabel = Label(pw, 'Samples', grid=(row, 0))
        self.filterSamplesCheckBox = CheckBox(pw, checked=mv.Sample in self.hitAnalysis._activeFilters,
                                              callback=partial(self._setFilterType, mv.Sample), grid=(row, 1))
        row += 1
        self._sampleFilterWidget = _haWidgets.SamplesFilteringGroupWidget(self, layout=pw, guiRow=row, callback=self._filterChanged)
        self.hitAnalysis._sampleFilter = self._sampleFilterWidget
        row += self._sampleFilterWidget._guiRow
        # HLine(pw, grid=(row, 0), gridSpan=(1, 3), height=15)  # colour=getColours()[DIVIDER],

    #####################################################################
    #####################  Widgets callbacks  ###########################
    #####################################################################

    def _buildSubstancesTable(self):
        self.substanceTable.dataFrame = self.getSubstancesData()

    def _buildSampleTable(self):
        self.sampleTable.dataFrame = self.getSamplesData()

    def _initHitAnalysisSettings(self, updateAll=True):
        """ Ensure the HitAnalyisBase clase is in sync with this gui at startup."""
        matchingEngine = self.matchingEngineOptions.get()  #todo
        trainingSetFilePath = ''  #todo
        with self.hitAnalysis.settingsChanged.blockChanges():
            self.hitAnalysis.calculationMode = self.calculationModeOptions.get()
            self.hitAnalysis.calculationEngine = self.calculationEngineOptions.get()
            self.hitAnalysis.displacementEngine = self.displacementEngineOptions.get()
            self.hitAnalysis.totalScoreEngine = self.totalScoreOptions.get()
            self.hitAnalysis.scaleDeltaScore = self.scaleTotScore.get()
            self.hitAnalysis.relativeSNRatioEngine = self.relativeSNROptions.get()
            self.hitAnalysis.totalMatchingScoreEngine = self.totalMatchingScoreOptions.get()

        if updateAll:
            self.updateAll()

    def selectDataTable(self, dataTable):
        self.hitScatterPlot.clear()
        self._dataTable = dataTable
        df = hLib.getDataFrameFromScreeningDataTable(dataTable)
        sgDict = dataTable.getMetadata(mv.SGpids)
        self.hitAnalysis._setSpectrumGroups(sgDict)
        self.data = df
        if self.viewMode == SampleViewMode:
            self.sampleTable.selectFirstRow(doCallback=True)
        if self.viewMode == SubstanceViewMode:
            self.substanceTable.selectFirstRow(doCallback=True)

    def _flagMenuCallback(self, *args):
        """Set the flag to selected match on the Matching Table """
        flag = self.flagPulldown.get()
        flag = flag if flag in mv.HitFlags else None
        pids = self.matchingTable.getSelectedMatchingProperty(columnHeader=mv.Reference_SubstancePid)
        newDataFrame = hLib._setFlagLabelToReferences(self.data, pids, flag)
        if flag in [mv.EXCLUDED, None]:
            self._setData(newDataFrame, updateDeltaShift=True, updateDeltaScores=False, updateDisplacementScores=True)
        else:
            self._setData(newDataFrame, updateDeltaShift=False, updateDeltaScores=False, updateDisplacementScores=False)

    def _commentCallback(self, *args):
        """Set the comment to selected match on the Matching Table """
        comment = self.matchComment.get()
        ids = self.matchingTable.getSelectedMatchingProperty(columnHeader=mv._ID)
        newDataFrame = hLib._setCommentToReferences(self.data, ids, comment)
        self._setData(newDataFrame, updateDeltaShift=False, updateDeltaScores=False, updateDisplacementScores=False)

    def _createReport(self):
        """ Create a report from the selected dataTable"""
        dataTable = self._dataTable
        haSettings = self.hitAnalysis.getSettingsDict()
        dataTable.setMetadata(mv.HitAnalysisSettings, haSettings)


    def _setDataFromPulldown(self, *args):
        selectedObject = self._dataTablePulldown.getObject()
        selectedText = self._dataTablePulldown.getText()
        if selectedText == NEW:
            self._createEmptyDataTable()
            return
        if selectedText == EmptySpace:
            return
        else:
            if selectedObject is not None:
                self.selectDataTable(selectedObject)

    def _setFilterMaxRow(self, value):
        self._filterMaxRows = value
        self._filterChanged()

    def _setFilterType(self, mode, value):
        if value == True:
            if mode in self.hitAnalysis._activeFilters:
                return
            else:
                self.hitAnalysis._activeFilters += [mode]
        else:
            if mode in self.hitAnalysis._activeFilters:
                self.hitAnalysis._activeFilters.pop(self.hitAnalysis._activeFilters.index(mode))
        self._filterChanged()

    def _filterChanged(self, *args):
        if self.filterButton.isChecked():
            self._setIconUpdatesDetected()
        #update the hitAnalysis.filter

    def _createEmptyDataTable(self):
        sgDict = {k: None for k in mv.SGsPrefixes}
        popup = _haWidgets._SetupNewHAPopup(moduleParent=self, spectrumGroupsDict=sgDict,
                                            dsNameEditable=True, isEditMode=False, title='Setup New DataTable')
        popup.show()
        popup.raise_()

        if popup.exec_():
            _kwargs = popup._kwargs
            dsName = _kwargs.get(_haWidgets.DSName)
            ### create PeakMatchesDataframe
            df = mdf.PeakMatches1D()

            ### create Main DataTable
            dataTable = hLib._newDTfromDF(df, project=self.project, dsName=dsName, )
            ### Update SGroups in their Dataframe
            for v in mv.SGsPrefixes:
                sgDict[v] = _kwargs.get(v)

            ### Add empty placeholders on PeakMatchesDataframe
            addPlaceholders = True
            if addPlaceholders:
                sgPids = list(sgDict.values())
                sgs = [self.project.getByPid(sg) for sg in sgPids]
                df = hLib._addPlaceHolders(df, *sgs)
            hLib._updateDataTableFrame(dataTable, df, sgDict=sgDict)

            ### Finally select the new dataTable from pulldown. This will take care of setting on the HA base and updates
            self._dataTablePulldown.addItem(dataTable.pid, dataTable)
            self._dataTablePulldown.select(dataTable.pid)

        else:  # creation was cancelled, reselect the previous
            if self._dataTable:
                self._dataTablePulldown.select(self._dataTable)
            else:
                self._dataTablePulldown.select(EmptySpace)

    def _recalculateMatchingScore(self):
        newData = self.hitAnalysis._recalculateMatchingScoresData()
        self.data = newData

    def _showEditSpGroups(self):

        if self._dataTable:
            popup = _haWidgets._SetupNewHAPopup(moduleParent=self, dsName=self._dataTable.name,
                                                spectrumGroupsDict=self.spectrumGroupsData,
                                                dsNameEditable=False, isEditMode=True, title='Edit SpectrumGroups')
            popup.show()
            popup.raise_()
            if popup.exec_():
                sgDict = popup._kwargs
                hLib.updateSGroupsInMatchingDataTable(self._dataTable, sgDict)
                self.hitAnalysis._setSpectrumGroups(sgDict)
        else:
            MessageDialog.showWarning('', 'Select a dataTable first')

    def _haSettingsChanged(self, theProperty, value):
        """
        :param property: the hitAnalysis watchedProperty
        :param value: the newValue. This will fire a set of registered calls.
        """
        setattr(self.hitAnalysis, theProperty, value)
        self._updateDataTableMetaDataOnSettingsChanged()

    def _updateDataTableMetaDataOnSettingsChanged(self):
        if self._dataTable is not None:
            haSettings = self.hitAnalysis.getSettingsDict()
            haSettingsD = _makeSerialisable(haSettings)
            haSettingsD.update({'Module': str(self.gid)})
            self._dataTable.setMetadata(mv.HitAnalysisSettings, haSettingsD)

    def _silentCallback(self, *args, **kwargs):
        self._setIconUpdatesDetected()

    def _setEnabledUpdatesOnSettingChanged(self, value):
        self.hitAnalysis.autoUpdateEnabled = value
        if not value:
            if not self._lastUpdateIcon:
                self._setIconUpdatesSuspended()
            else:
                self._setLastUpdateIcon()
        else:
            if self.hitAnalysis.settingsChanged._blockingLevel > 0:
                v = MessageDialog.showYesNo('Detected changes in calculation settings',
                                            'Do you want to refresh the data?')
                if v:
                    self.updateAll()
                else:
                    getLogger().warn('Auto-update enabled. They might be suspended changes. Refresh module.')
                    self._setIconUpdatesDetected()
            self._setLastUpdateIcon()

    def _showMatchesEditPanel(self, *args):
        value = self.matchesEditPanelButton.isChecked()
        if value:
            self.bottomRightFrame.show()

        else:
            self.bottomRightFrame.hide()

    def _setEnabledUpdatesOnPeakChanged(self, value):
        self.updatesOnPeakChanged = value
        if not value:
            if not self._lastUpdateIcon:
                self._setIconUpdatesSuspended()
            else:
                self._setLastUpdateIcon()
        else:
            if len(self._peaksChangedQueue) > 0:
                v = MessageDialog.showYesNo('Detected  peak changes', 'Do you want to refresh the data?')
                if v:
                    self.updateAll()
                else:
                    getLogger().warn('Auto-update enabled. They might be suspended changes. Refresh module.')
                    self._setIconUpdatesDetected()
            else:
                self._setLastUpdateIcon()

    def _setLastUpdateIcon(self):
        if isinstance(self._lastUpdateIcon, Icon):
            self.updateButton.setIcon(self._lastUpdateIcon)

    def _setIconUpdatesSuspended(self):
        icon = Icon('icons/update_suspended')
        self.updateButton.setIcon(icon)
        self._lastUpdateIcon = icon

    def _setIconUpdatesDone(self):
        icon = Icon('icons/update_done')
        self.updateButton.setIcon(icon)
        # self._lastUpdateIcon = icon

    def _setIconUpdatesDetected(self):
        icon = Icon('icons/update_detected')
        self.updateButton.setIcon(icon)
        self._lastUpdateIcon = icon

    def _updateDataSetPulldown(self, datasets=None, selectObj=None, doCallback=True):
        pulldown = self._dataTablePulldown
        if datasets is None:
            datasets = hLib._getScreeningDatatables(self.project)
        if not selectObj:
            selectObj = pulldown.getSelected()
        texts = [NEW] + [x.name for x in datasets]
        objects = [None] + datasets
        pulldown.setData(texts=texts,
                         headerText=EmptySpace,
                         headerEnabled=False,
                         objects=objects)
        if not doCallback:
            with pulldown.blockWidgetSignals(recursive=False, additionalWidgets=[pulldown, ]):
                pulldown.select(selectObj)
        else:
            pulldown.select(selectObj)

    def updateHitScatterPlot(self):
        self.hitScatterPlot.updatePlot()

    def _viewModeChanged(self):
        viewMode = self.tableModeRadioButtons.getSelectedText()
        self.viewMode = viewMode

    def _filterModeChanged(self):
        filterMode = self.filterButton.isChecked()
        self.hitAnalysis._applyFilters = filterMode
        self._viewModeChanged()

    def _displayTableByMode(self, viewMode, rebuild=True):

        if viewMode == MatchesViewMode:
            self.hPlotsTableSplitter.hide()
            pids = self.data[mv.Reference_SubstancePid].dropna().unique()
            self.matchingTable.clean()
            matchingDataFrame = self.getMatchesDataForPids(pids)
            matchingDataFrame = hLib._removePlaceHolders(matchingDataFrame)  # don't include placeholder on GUI
            self.matchingTable.dataFrame = matchingDataFrame
            # self.matchingTable.selectFirstRow()
            lastSelectedSpPids = self._lastTablesSelections.get(_haWidgets.LastSelectedReferenceSingleMatchIDs)
            if len(lastSelectedSpPids) > 0:
                self.matchingTable.selectRowsByValues(values=lastSelectedSpPids, headerName=self.matchingTable._selectionHeader,
                                                      doCallback=False)
                self.matchingTable.selectionCallback()  # Do callback only once
            return

        self.hPlotsTableSplitter.show()
        if viewMode == SampleViewMode:
            self.substanceTable.hide()
            self.sampleTable.show()
            if rebuild:
                dataFrame = self.getSamplesData()
                self.sampleTable.dataFrame = dataFrame
            lastSelectedSpPids = self._lastTablesSelections.get(_haWidgets.LastSelectedTargets)
            if len(lastSelectedSpPids) > 0:
                self.sampleTable.selectRowsByValues(values=lastSelectedSpPids, headerName=self.sampleTable._selectionHeader, doCallback=False)
                self.sampleTable.selectionCallback() #Do callback only once
            else:
                self.matchingTable.clean()
                self.sampleTable.selectFirstRow()
        else:
            self.substanceTable.show()
            self.sampleTable.hide()
            if rebuild:
                dataFrame = self.getSubstancesData()
                self.substanceTable.dataFrame = dataFrame
                self.hitScatterPlot.dataFrame = dataFrame
            lastSelectedReferencesPids = self._lastTablesSelections.get(_haWidgets.LastSelectedReferences)
            if len(lastSelectedReferencesPids) > 0:
                self.substanceTable.selectRowsByValues(values=lastSelectedReferencesPids, headerName=self.substanceTable._selectionHeader, doCallback=False)
                self.substanceTable.selectionCallback() #Do callback only once
                values= self._lastTablesSelections.get( _haWidgets.LastSelectedReferenceSingleMatchIDs, [])
                self.matchingTable.selectRowsByValues(values=values, headerName=self.matchingTable._selectionHeader, doCallback=False)
                self.matchingTable.selectionCallback() #Do callback only once

            else:
                self.matchingTable.clean()
                self.substanceTable.selectFirstRow()

            self.hitScatterPlot.updatePlot()

    def _openNewSpectrumDisplay(self, spectrum):
        """ open a new spectrum display """

        if not isinstance(spectrum, Spectrum):
            return
        spectrumDisplay = self.mainWindow.newSpectrumDisplay(spectrum)
        if len(spectrumDisplay.strips) > 0:
            self.current.strip = spectrumDisplay.strips[0]
        self.area.moveModule(spectrumDisplay, position='top', neighbor=self)
        return spectrumDisplay

    def _showPeaksOnStrip(self, strip, peaks):
        extraPpmLimit = self.xZoomWidthWidget.getValue()
        heightFactor = self.yZoomWidthWidget.getValue()
        autoZoom = self.autoZoomPeaksCheckBox.get()
        _show1DPeaksOnStrip(strip, peaks, extraPpmLimit=extraPpmLimit,
                                 heightFactor=heightFactor, autoZoom=autoZoom)

    def _setZoomPeakWidgetFromStrip(self):
        """
        Set the zoom widget from the current strip ratios
        :return:
        """
        try:
            factors = self._getZoomFactorsFromCurrentStrip()
            if factors:
                ppmFactor, heightFactor = factors
                self.xZoomWidthWidget.setValue(ppmFactor)
                self.yZoomWidthWidget.setValue(heightFactor)
        except Exception as err:
            showWarning('Error', 'Cannot set window factors from selected strip. %s' % err)

    def _getZoomFactorsFromCurrentStrip(self):
        """
        Get the zoom parameters to set on window limits
        :return:
        """
        if not self.current.strip:
            showWarning('Select a strip', 'Cannot get display coordinates. Select a strip first.')
            return

        maxPeak = None
        if self.current.peaks:
            maxPeak = sorted(self.current.peaks, key=lambda x: abs(x.height) if x and x.height else 0, reverse=True)[0]

        axisL, axisR, axisB, axisT = self.current.strip.zoomState
        xRange = np.absolute(np.array([axisL, axisR]))
        yRange = np.absolute(np.array([axisB, axisT]))
        maxYRange = np.max(yRange) if np.max(yRange) > 0 else 1  # avoid 0 divisions
        ppmFactor = abs(np.max(xRange) - np.min(xRange)) / 2
        if maxPeak:  # if there is a current peak, use its height
            peakHeight = abs(maxPeak.height)
            heightFactor = 1 - peakHeight / maxYRange
        else:
            heightFactor = abs(np.min(yRange) / maxYRange)
        return round(ppmFactor, 3), round(heightFactor * 100, 2)

    def _tabClicked(self, _int):
        if self.topRighTabtwidget.tabText(_int) == _haWidgets.OtherPlots:
            self.otherPlotsWidget._displayMolecules()

    def _getObjectsByPids(self, pids):
        objs = [self.project.getByPid(x) for x in pids if isinstance(x, str)]
        return objs

    def _cleanData(self):
        self.data = mdf.PeakMatches1D()
        self.hitScatterPlot.clear()
        self._displayTableByMode(self.viewMode)

    def _addMarkSelectionCallback(self):
        isChecked = self.addMarOnSelectionCheckBox.get()
        if not isChecked:
            if self.matchingTable._lastMark:
                self.matchingTable._lastMark.delete()

    ###### Display callbacks ######

    def _getDisplays(self):
        """
        Return the selected display in the setting listWidget
        """
        displays = []
        # check for valid displays
        gids = self.displaysWidget.getTexts()

        if len(gids) == 0:
            getLogger().warning('No Display(s). Open or select a Display')
            return []
        for gid in gids:
            if gid == LASTDISPLAY:
                availableDisplays = self.mainWindow.spectrumDisplays
                if len(availableDisplays) > 0:
                    displays.append(availableDisplays[-1])
            else:
                display = self.application.getByGid(gid)
                displays.append(display)
        return list(set(displays))

    def _getStrips(self):
        displays = self._getDisplays()
        strips = []
        for display in displays:
            if display is not None:
                if len(display.strips) > 0:
                    strip = display.strips[-1]
                    if not strip.isDeleted:
                        strips.append(strip)
        return strips

    def _fillDisplayWidget(self):
        ll = ['> select-to-add <'] + [LASTDISPLAY] + [display.pid for display in self.mainWindow.spectrumDisplays]
        self.displaysWidget.pulldownList.setData(texts=ll)

    def _displaySpectra(self, spectra, spectrumDisplays=[], toggledOffSpectra=[]):
        """
        :param spectra: list of spectra
        :param spectrumDisplays: optional, a list of display where to show the spectra
        :param toggledOffSpectra: optional  a list of spectra to display but keep toggled off
        :return: None
        """
        displays = spectrumDisplays or self._getDisplays()
        # we need to keep the display open all the time. otherwise clear will close the current display module depending on the preferences
        closeSpectrumDisplayOnLastSpectrum = self.application.preferences.appearance.closeSpectrumDisplayOnLastSpectrum
        self.application.preferences.appearance.closeSpectrumDisplayOnLastSpectrum = False
        with notificationEchoBlocking():
            for display in displays:
                if display and not display.isDeleted:
                    display.clearSpectra()
                    if not display.isDeleted:
                        if len(display.strips) > 0:
                            for sp in spectra:
                                if isinstance(sp, Spectrum):
                                    display.displaySpectrum(sp)
                                    if sp in toggledOffSpectra:
                                        display.setVisibleSpectrum(sp, False)
                    self._setStackModeCallback()
        #  restore preferences
        self.application.preferences.appearance.closeSpectrumDisplayOnLastSpectrum = closeSpectrumDisplayOnLastSpectrum

    def _setStackModeCallback(self):
        strips = self._getStrips()
        for strip in strips:
            state = self.stackSpectraCheckBox.get()
            strip.setStackingMode(state)

    def restoreWidgetsState(self, **widgetsState):
        self._updateSilent = True
        # with self.blockWidgetSignals():
        super().restoreWidgetsState(**widgetsState)
        self._updateSilent = False
        ## restore and apply filters correctly
        self.hitAnalysis._applyFilters = self.filterButton.isChecked()
        ## apply the HA base class property as from the layout state
        self._initHitAnalysisSettings(False)
        self.updateAll(saveToDataTable=False,
                       updateDeltaShift=True,
                       updateDeltaScores=False,
                       updateDisplacementScores=True)

    def _closeModule(self):
        _NotifierHandler._unRegisterNotifiers()
        hLib._updateDataTableFrame(self._dataTable, self.data)
        self.sampleTable._close()
        self.substanceTable._close()
        self.matchingTable._close()
        self.hitAnalysis.settingsChanged.deregister()
        super()._closeModule()


class _NotifierHandler():
    _notifiers = {}

    def __init__(self, guiModule, *args, **kwargs):
        self.guiModule = guiModule
        self._setupNotifiers(guiModule)

    @staticmethod
    def _setupNotifiers(gm):

        _NotifierHandler._notifiers.update({
            'onCurrentPeak'     : Notifier(gm.current,
                                           [Notifier.CURRENT],
                                           targetName=Peak._currentAttributeName,
                                           callback=partial(_NotifierHandler._onCurrentPeak, gm),
                                           onceOnly=True),
            'onCurrentSubstance': Notifier(gm.current,
                                           [Notifier.CURRENT],
                                           targetName=Substance._currentAttributeName,
                                           callback=partial(_NotifierHandler._onCurrentSubstance, gm),
                                           onceOnly=True),

            'onDeletePeak'      : Notifier(gm.project,
                                           [Notifier.DELETE],
                                           targetName=Peak.className,
                                           callback=partial(_NotifierHandler._peakDeleted, gm),
                                           onceOnly=True),

            'onCreatePeak'      : Notifier(gm.project,
                                           [Notifier.CREATE],
                                           targetName=Peak.className,
                                           callback=partial(_NotifierHandler._peakCreated, gm),
                                           onceOnly=True),

            'onChangePeak'      : Notifier(gm.project,
                                           [Notifier.CHANGE],
                                           targetName=Peak.className,
                                           callback=partial(_NotifierHandler._peakChanged, gm),
                                           onceOnly=True),

            'onCreateDataTable' : Notifier(gm.project,
                                           [Notifier.CREATE],
                                           targetName=DataTable.className,
                                           callback=partial(_NotifierHandler._dataTableCreated, gm),
                                           onceOnly=True),
            'onRenameDataTable' : Notifier(gm.project,
                                           [Notifier.RENAME],
                                           targetName=DataTable.className,
                                           callback=partial(_NotifierHandler._dataTableRenamed, gm),
                                           onceOnly=True),

            'onDeleteDataTable' : Notifier(gm.project,
                                           [Notifier.DELETE],
                                           targetName=DataTable.className,
                                           callback=partial(_NotifierHandler._dataTableDeleted, gm),
                                           )
            })

    @staticmethod
    def _unRegisterNotifiers():
        for k, v in _NotifierHandler._notifiers.items():
            if v is not None:
                v.unRegister()

    #### PEAKS ####
    @staticmethod
    def _onCurrentPeak(guiModule, data):
        pass
        # nothing should happen

    @staticmethod
    def _peakChanged(guiModule, data):
        peak = data[Notifier.OBJECT]
        if guiModule.updatesOnPeakChanged:
            if peak and not peak.isDeleted and hLib._pidIsInDf(guiModule.data, peak.pid):
                df = hLib._updatePeakOnDF(guiModule.data, peak.pid, guiModule.project, recalculateDeltaShifts=True)
                guiModule.data = df
                # guiModule.updateAll(updateDeltaShift=False, updateSignalChangeScores=True,)
        else:
            guiModule._peaksChangedQueue.add(peak)
            guiModule._setIconUpdatesDetected()

    @staticmethod
    def _applyChangesToQueue(guiModule):
        peaks = guiModule._peaksChangedQueue
        df = None
        for peak in peaks:
            if peak.isDeleted:
                pid = peak.pid.strip('-Deleted')
                if hLib._pidIsInDf(guiModule.data, pid):
                    df = hLib._updatePeakOnDF(guiModule.data, pid, guiModule.project, deletePeak=True, recalculateDeltaShifts=False)
            else:
                if peak and not peak.isDeleted and hLib._pidIsInDf(guiModule.data, peak.pid):
                    df = hLib._updatePeakOnDF(guiModule.data, peak.pid, guiModule.project, recalculateDeltaShifts=False)
            if df is not None:
                guiModule.hitAnalysis.data = df
                hLib._updateDataTableFrame(guiModule._dataTable, df)  # update dataTable objec
                guiModule.hitAnalysis.updateDeltaShifts()
        guiModule.hitAnalysis.updateSignalChangeScores()
        guiModule.hitAnalysis.updateDisplacementScores()

    @staticmethod
    def _peakDeleted(guiModule, data):
        """
        TODO remove peak in any places from the main dataTable
        check if the peak belongs to any of the peaklists in the dataframe
        """
        peak = data[Notifier.OBJECT]
        if guiModule.updatesOnPeakChanged:
            if peak and not peak.isDeleted and hLib._pidIsInDf(guiModule.data, peak.pid):
                df = hLib._updatePeakOnDF(guiModule.data, peak.pid, guiModule.project, deletePeak=True,
                                          recalculateDeltaShifts=True)
                guiModule.data = df
                guiModule.updateAll(updateDeltaShift=False, updateDeltaScores=True)
        else:
            guiModule._peaksChangedQueue.add(peak)
            guiModule._setIconUpdatesDetected()

    @staticmethod
    def _peakCreated(guiModule, data):
        """
        To be defined. Maybe automatically add a row in the main dataTable?
        """
        pass
        # getLogger().warn('_peakCreated notifier not implemeted')

    #### DataTableS ####
    @staticmethod
    def _dataTableCreated(guiModule, data):
        newObj = data.get('object')
        if newObj.getMetadata(mv.DataTableType) == mv.DSkey:
            guiModule._updateDataSetPulldown(datasets=[newObj])

    @staticmethod
    def _dataTableRenamed(guiModule, data):
        newSelectedObj = data.get('object')
        guiModule._updateDataSetPulldown(selectObj=newSelectedObj, doCallback=False)

    @staticmethod
    def _dataTableDeleted(guiModule, data):
        """
        Called on deletion of a DataTable obj
        """
        deletedDataSet = data['object']
        selectedDataSet = guiModule._dataTablePulldown.get()
        if deletedDataSet == selectedDataSet:
            guiModule._cleanData()
        datasets = [x for x in hLib._getScreeningDatatables(guiModule.project) if x != deletedDataSet]

        guiModule._updateDataSetPulldown(datasets, selectedDataSet)

    #### SPECTRUM ####
    @staticmethod
    def _spectrumChanged(guiModule, data):
        """
        TODO change spectrum property. This is dangerous one because we can't specify what has changed,
        therefore difficult to say what we need to replace in the gui/dataframe
        """
        getLogger().warn('_spectrumChanged notifier not implemented')

    #### SUBSTANCES ####
    @staticmethod
    def _onCurrentSubstance(guiModule, data):
        substances = guiModule.current.substances
        if guiModule.viewMode == SubstanceViewMode:
            suTable = guiModule.substanceTable
            alreadySelectedSubstances = suTable._getSelectedSubstances()
            if alreadySelectedSubstances != substances:
                suTable._selectSubstances(substances)
        if guiModule.viewMode == SampleViewMode:
            saTable = guiModule.sampleTable
            saTable._selectSamplesForSubstances(substances)
        if guiModule.viewMode == MatchesViewMode:
            matchesTable = guiModule.matchingTable
            pids = [su.pid for su in substances]
            matchesTable.selectRowsByValues(values=pids, headerName=mv.Reference_SubstancePid, doCallback=True)

def main():
    from ccpn.ui.gui.widgets.Application import TestApplication
    from ccpn.ui.gui.widgets.CcpnModuleArea import CcpnModuleArea

    app = TestApplication()
    win = QtWidgets.QMainWindow()
    moduleArea = CcpnModuleArea(mainWindow=None, )
    m = HitsAnalysisGuiModule(mainWindow=None)

    data = hLib._getMockPeakMatches1D(50, 10)
    # data = data.loc[data.index.repeat(10)]
    m.data = data
    ii = hLib.getDFforSubstancePids(m.data, ['SU:Substance_2', 'SU:Substance_1'])
    # print(ii[mv.Reference_Relative_SNRSubstancePid])
    v1, v2, v3 = data[mv.Target_PeakHeight], data[mv.Control_PeakHeight], data[mv.Displacer_PeakHeight]
    # print(data[[mv.Target_PeakHeight, mv.Control_PeakHeight, mv.Displacer_PeakHeight]])
    rdata = m.substancesData
    a = rdata[mv.Reference_Relative_SNR].values
    # print('SimpleRatio:',pa.SimpleRatio.calculate(v1, v2))
    # print('W',pa.WLOGSYFactor.calculate(v1, v2))
    # print(data[[mv.Target_PeakHeight, mv.Control_PeakHeight, mv.Displacer_PeakHeight]])
    # print('Fraction', pa.DisplacementFraction.calculate(5, 6, 1))

    m.hitAnalysis.updateDeltaShifts()
    m.hitAnalysis.updateSignalChangeScores()
    moduleArea.addModule(m)
    win.setCentralWidget(moduleArea)
    win.resize(1000, 500)
    win.show()
    app.start()


if __name__ == '__main__':
    main()
