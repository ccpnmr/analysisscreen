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
__date__ = "$Date: 2020-09-07 10:28:42 +0000 (Mon, September 07, 2020) $"
#=========================================================================================
# Start of code
#=========================================================================================


######## gui/ui imports
from PyQt5 import QtCore, QtWidgets
from ccpn.ui.gui.modules.CcpnModule import CcpnModule
from ccpn.ui.gui.widgets.RadioButtons import RadioButtons
from ccpn.ui.gui.widgets.Button import Button
from ccpn.ui.gui.widgets.Icon import Icon
from ccpn.ui.gui.widgets.PulldownList import PulldownList
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.widgets.Column import Column
from ccpn.ui.gui.widgets.table.CustomPandasTable import CustomDataFrameTable
from ccpn.framework.lib.experimentAnalysis.calculationModels._libraryFunctions import (calculateUncertaintiesError,
                                                                                       peakErrorBySNRs)
from ccpn.ui.gui.widgets.CompoundWidgets import ListCompoundWidget
from ccpn.AnalysisScreen.gui.modules.HitAnalysisGuiModule import _show1DPeaksOnStrip
from ccpn.util.Logging import getLogger

######## core imports
import pandas as pd
from functools import partial
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
import ccpn.AnalysisScreen.gui.widgets.HitAnalyisWidgets as _haWidgets
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.HitAnalysisLib as hLib
from ccpn.core.lib.ContextManagers import notificationEchoBlocking
from ccpn.core.Peak import Peak
from ccpn.core.Spectrum import Spectrum
from ccpn.core.lib.Notifiers import Notifier
from ccpn.ui.gui.widgets.CheckBox import CheckBox


SampleMergeMode = _haWidgets.Samples
SubstanceMergeMode = _haWidgets.Substances
ALL = 'All'
SELECT = '< Select >'
MergeModes = [SubstanceMergeMode, SampleMergeMode, ALL]

RatioControlColumn = 'RatioControl'
RatioTargetColumn = 'RatioTarget'
QBindColumn = 'QBind'

C = '_c'
T = '_t'
C0 = '_c0'
CX = '_cX'
T0 = '_t0'
TX = '_tX'
CH0 = f'{mv.Control_PeakHeight}{C0}'
CHX = f'{mv.Control_PeakHeight}{CX}'
CN0 = f'{mv.Control_}{mv.SN}{C0}'
CNX = f'{mv.Control_}{mv.SN}{CX}'
CP0 = f'{mv.Control_PeakPosition}{C0}'
CPX = f'{mv.Control_PeakPosition}{CX}'
CPID0 = f'{mv.Control_PeakPid}{C0}'
CPIDX = f'{mv.Control_PeakPid}{CX}'
CFLAG = f'{mv.Reference_Flag_Label}{C}'
CANN = f'{mv.Annotation}{C}'
CSUB = f'{mv.Reference_SubstanceName}{C}'
CSUBPID = f'{mv.Reference_SubstancePid}{C}'
CSA = f'{mv.Sample_Name}{C}'

CR = f'{mv.Control_}ratio'
CRE = f'{mv.Control_}RatioError'

SMILES = 'smiles'

#### Target defs
TPID0 = f'{mv.Target_PeakPid}{T0}'
TPIDX = f'{mv.Target_PeakPid}{TX}'
TH0 = f'{mv.Target_PeakHeight}{T0}'
THX = f'{mv.Target_PeakHeight}{TX}'
TN0 = f'{mv.Target_}{mv.SN}{T0}'
TNX = f'{mv.Target_}{mv.SN}{TX}'
TP0 = f'{mv.Target_PeakPosition}{T0}'
TPX = f'{mv.Target_PeakPosition}{TX}'
TFLAG = f'{mv.Reference_Flag_Label}{T}'
TR = f'{mv.Target_}ratio'
TRE = f'{mv.Target_}RatioError'

# Scores
SCORE = 'score'
SCOREERROR = 'ScoreError'


class QBindAnalysis(CcpnModule):
    includeSettingsWidget = True
    maxSettingsState = 2
    settingsPosition = 'left'
    className = 'QBindAnalysis'
    _internalColumns = []  # Why this

    def __init__(self, mainWindow, name='QBind Analysis', **kwds):
        super(QBindAnalysis, self)
        CcpnModule.__init__(self, mainWindow=mainWindow, name=name)
        self.project = None
        self.mainWindow = None
        self.application = None
        self.current = None
        self.mergeOnHeaderNames = []

        if mainWindow:
            self.mainWindow = mainWindow
            self.project = self.mainWindow.project
            self.application = self.mainWindow.application
            self.moduleArea = self.mainWindow.moduleArea
            self.preferences = self.application.preferences
            self.current = self.application.current

        self._data = pd.DataFrame()
        self._controlDataFrame = pd.DataFrame()
        self._targetDataFrame = pd.DataFrame()
        self._createMainWidgets()
        self._createSettingsWidgets()
        self._file = None

        self._peakChangeNotifier = self.setNotifier(self.project,
                                                    [Notifier.CHANGE],
                                                    Peak.className,
                                                    callback=self._updateDataOnPeakChange,
                                                    onceOnly=True)

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, dataFrame):
        """
        set data and refresh table
        """
        self._data = dataFrame
        self._table.dataFrame = dataFrame
        self.setDataFrame = dataFrame

    def _addAnnotation(self, df, columnName):
        for ix, row in df.iterrows():
            obj = self.project.getByPid(row[columnName])
            if obj is None:
                continue
            df.loc[ix, mv.Annotation] = obj.annotation
        return df

    def _calculateRatiosAndErrors(self, mergedDf):
        for ix, row in mergedDf.iterrows():

            c0 = row[CH0]
            cx = row[CHX]
            t0 = row[TH0]
            tx = row[THX]
            cN0 = row[CN0]
            cNx = row[CNX]
            tN0 = row[TN0]
            tNx = row[TNX]
            ## Scores
            try:
                cr = cx / c0
                tr = tx / t0
                qbind = tr / cr
                cre = peakErrorBySNRs([cN0, cNx], factor=cr)
                tre = peakErrorBySNRs([tN0, tNx], factor=tr)
                qbindError = calculateUncertaintiesError(cr, tr, cre, tre)
            except Exception as err:
                cr = None
                tr = None
                qbind = None
                cre = None
                tre = None
                qbindError = None
                getLogger().warning(f'Impossible to calculate scores for row index: {ix}. {err}')
            mergedDf.loc[ix, CR] = cr
            mergedDf.loc[ix, TR] = tr
            mergedDf.loc[ix, CRE] = cre
            mergedDf.loc[ix, TRE] = tre
            mergedDf.loc[ix, SCORE] = qbind
            mergedDf.loc[ix, SCOREERROR] = qbindError

        return mergedDf

    def _addSmiles(self, dataframe):
        for i, row in dataframe.iterrows():
            substancePid = row[CSUBPID]
            substance = self.project.getByPid(substancePid)
            if substance is not None:
                smiles = substance.smiles
                dataframe.loc[i, SMILES] = smiles
        return dataframe

    def _getExcludedMatchesID(self, df, ):
        excludedIDs = df[df[mv.Reference_Flag_Label] == mv.EXCLUDED][mv._ID]
        return excludedIDs.values

    def _updateDFforPeak(self, df, peak):
        affectedIndexes = []
        indexesControl = df[df[mv.Control_PeakPid] == peak.pid]['_ID'].values
        indexesTarget = df[df[mv.Target_PeakPid] == peak.pid]['_ID'].values
        affectedIndexes.extend(list(indexesControl))
        affectedIndexes.extend(list(indexesTarget))
        affectedIndexes = list(set(affectedIndexes))
        columnPrefixes = hLib._getColumnPrefixesByPeakPid(df, peak.pid)
        for index in affectedIndexes:
            for columnPrefix in columnPrefixes:
                dd = {mv.Pid   : peak.pid, mv.Position: peak.position[0], mv.Height: peak.height,
                      mv.Volume: peak.volume, mv.LW: peak.lineWidths[0], mv.SNR: peak.signalToNoiseRatio}
                for suffix, value in dd.items():
                    df.loc[index, columnPrefix + mv.Peak + suffix] = value
        return df

    def _updateDataOnPeakChange(self, data):
        """
        Update the input dataTables when a change occurs to the objects present in the table.
        :return: None

        """
        peak = data[Notifier.OBJECT]
        if self._controlDataFrame.empty or mv._ID not in self._controlDataFrame:
            return
        if self._targetDataFrame.empty or mv._ID not in self._targetDataFrame:
            return

        self._controlDataFrame = self._updateDFforPeak(self._controlDataFrame, peak)
        self._targetDataFrame = self._updateDFforPeak(self._targetDataFrame, peak)

        self.updateAll()
        print('Done here')

    def _mergeDataFrames(self):
        """ Merge two dataFrame by the referencePeakPid. Could be implemented to use a matchingID or other uniqueIdentifiers.
        Note merging by substanceName could cause troubles. do not use that.
        """
        controlDataFrame = pd.DataFrame()
        targetDataFrame = pd.DataFrame()
        self._addAnnotation(self._controlDataFrame, mv.Reference_PeakPid)
        self._addAnnotation(self._targetDataFrame, mv.Reference_PeakPid)

        controlDataFrame[mv.Reference_PeakPid] = self._controlDataFrame[mv.Reference_PeakPid]
        controlDataFrame[CPID0] = self._controlDataFrame[mv.Control_PeakPid]
        controlDataFrame[CPIDX] = self._controlDataFrame[mv.Target_PeakPid]
        controlDataFrame[CH0] = self._controlDataFrame[mv.Control_PeakHeight]
        controlDataFrame[CHX] = self._controlDataFrame[mv.Target_PeakHeight]
        controlDataFrame[CP0] = self._controlDataFrame[mv.Control_PeakPosition]
        controlDataFrame[CPX] = self._controlDataFrame[mv.Target_PeakPosition]
        controlDataFrame[CN0] = self._controlDataFrame[mv.Control_PeakSNR]
        controlDataFrame[CNX] = self._controlDataFrame[mv.Target_PeakSNR]
        controlDataFrame[CFLAG] = self._controlDataFrame[mv.Reference_Flag_Label]
        controlDataFrame[CANN] = self._controlDataFrame[mv.Annotation]
        controlDataFrame[CSUB] = self._controlDataFrame[mv.Reference_SubstanceName]
        controlDataFrame[CSUBPID] = self._controlDataFrame[mv.Reference_SubstancePid]
        controlDataFrame[CSA] = self._controlDataFrame[mv.Sample_Name]
        controlDataFrame.set_index(mv.Reference_PeakPid, inplace=True, drop=True)  # set index is needed for the merging
        ### Target
        targetDataFrame[TPID0] = self._targetDataFrame[mv.Control_PeakPid]
        targetDataFrame[TPIDX] = self._targetDataFrame[mv.Target_PeakPid]
        targetDataFrame[TH0] = self._targetDataFrame[mv.Control_PeakHeight]
        targetDataFrame[THX] = self._targetDataFrame[mv.Target_PeakHeight]
        targetDataFrame[TP0] = self._targetDataFrame[mv.Control_PeakPosition]
        targetDataFrame[TPX] = self._targetDataFrame[mv.Target_PeakPosition]
        targetDataFrame[TN0] = self._targetDataFrame[mv.Control_PeakSNR]
        targetDataFrame[TNX] = self._targetDataFrame[mv.Target_PeakSNR]
        targetDataFrame[TFLAG] = self._targetDataFrame[mv.Reference_Flag_Label]
        targetDataFrame[mv.Reference_PeakPid] = self._targetDataFrame[mv.Reference_PeakPid]
        targetDataFrame.set_index(mv.Reference_PeakPid, inplace=True, drop=True)  # set index needed for the merging
        mergedFrame = controlDataFrame.join(targetDataFrame)
        return mergedFrame

    def _setGuiTable(self):
        columns = [
            Column(headerText='Substance Name', getValue=CSUB, rawDataHeading=CSUB),
            Column(headerText='Reference Annotation', getValue=CANN, rawDataHeading=CANN),
            Column(headerText='Sample', getValue=CSA, rawDataHeading=CSA),
            Column(headerText='Flag', getValue=CFLAG, rawDataHeading=CFLAG),
            Column(headerText=SCORE, getValue=SCORE, rawDataHeading=SCORE),
            Column(headerText=SCOREERROR, getValue=SCOREERROR, rawDataHeading=SCOREERROR),
            Column(headerText='CH0', getValue=CH0, rawDataHeading=CH0, isHidden=True, isInternal=False, ),
            Column(headerText='CHX', getValue=CHX, rawDataHeading=CHX, isHidden=True, isInternal=False, ),
            Column(headerText='CN0', getValue=CN0, rawDataHeading=CN0, isHidden=True, isInternal=False, ),
            Column(headerText='CNX', getValue=CNX, rawDataHeading=CNX, isHidden=True, isInternal=False, ),
            Column(headerText='CP0', getValue=CP0, rawDataHeading=CP0, isHidden=True, isInternal=False, ),
            Column(headerText='CPX', getValue=CPX, rawDataHeading=CPX, isHidden=True, isInternal=False, ),
            Column(headerText='TH0', getValue=TH0, rawDataHeading=TH0, isHidden=True, isInternal=False, ),
            Column(headerText='THX', getValue=THX, rawDataHeading=THX, isHidden=True, isInternal=False, ),
            Column(headerText='TN0', getValue=TN0, rawDataHeading=TN0, isHidden=True, isInternal=False, ),
            Column(headerText='TNX', getValue=TNX, rawDataHeading=TNX, isHidden=True, isInternal=False, ),
            Column(headerText='TP0', getValue=TP0, rawDataHeading=TP0, isHidden=True, isInternal=False, ),
            Column(headerText='TPX', getValue=TPX, rawDataHeading=TPX, isHidden=True, isInternal=False, ),
            Column(headerText='SMILES', getValue=SMILES, rawDataHeading=SMILES, isHidden=True, isInternal=False, ),
            Column(headerText='CPID0', getValue=CPID0, rawDataHeading=CPID0, isHidden=True, isInternal=False, ),
            Column(headerText='CPIDX', getValue=CPIDX, rawDataHeading=CPIDX, isHidden=True, isInternal=False, ),
            Column(headerText='TPID0', getValue=TPID0, rawDataHeading=TPID0, isHidden=True, isInternal=False, ),
            Column(headerText='TPIDX', getValue=TPIDX, rawDataHeading=TPIDX, isHidden=True, isInternal=False, ),
            Column(headerText='REFPID', getValue=mv.Reference_PeakPid, rawDataHeading=mv.Reference_PeakPid,
                   isHidden=True, isInternal=False, ),
            Column(headerText='REFSUBPID', getValue=mv.Reference_SubstancePid, rawDataHeading=mv.Reference_SubstancePid,
                   isHidden=True, isInternal=False, ),
            ]

        self._table._columnDefs.setColumns(columns)

    def updateAll(self):
        """
        Update the table on the module
        :return:
        """

        table = self._table
        mergedFrame = self._mergeDataFrames()
        mergedFrame = self._calculateRatiosAndErrors(mergedFrame)
        mergedFrame = self._addSmiles(mergedFrame)
        self.data = mergedFrame
        table.setDataFrame(mergedFrame)

    def _createMainWidgets(self):
        self.mainWidget.setContentsMargins(5, 5, 5, 5)

        row = 0
        #table
        row += 1
        self._table = CustomDataFrameTable(self.mainWidget,
                                           dataFrame=self.data,
                                           enableExport=True,
                                           enableDelete=False,
                                           enableSearch=True,
                                           selectionCallback=self._selectionOnTable,
                                           actionCallback=self._selectionOnTable,
                                           grid=(row, 0))
        self._setGuiTable()

    def _createSettingsWidgets(self):
        self.settingsWidget.setContentsMargins(5, 5, 5, 5)
        # add Datasets to compare (list Widget)
        row = 0

        self.controlDataSetLabel = Label(self.settingsWidget, text='Control DataSet:', vAlign='l', grid=(row, 0))
        self.controlDataSetPulldown = PulldownList(parent=self.settingsWidget,
                                                   callback=partial(self._setDataFromPulldown, mv.Control),
                                                   grid=(row, 1))
        row += 1
        self.targetDataSetLabel = Label(self.settingsWidget, text='Target DataSet:', vAlign='l', grid=(row, 0))
        self.targetDataSetPulldown = PulldownList(parent=self.settingsWidget,
                                                  callback=partial(self._setDataFromPulldown, mv.Target),
                                                  grid=(row, 1))
        row += 1

        cL = Label(self.settingsWidget, 'Control Spectrum display(s)', grid=(row, 0))
        self.controlDisplaysWidget = ListCompoundWidget(self.settingsWidget,
                                                        grid=(row, 1), vAlign='top', hAlign='left',
                                                        vPolicy='minimum', orientation='top',
                                                        labelText='',  # don't use this label, offsets the layout
                                                        tipText='Show Control spectra in this displays(s)',
                                                        texts=[],
                                                        defaults=[]
                                                        )
        self.controlDisplaysWidget.setMaximumHeight(80)
        self._fillDisplayWidget(self.controlDisplaysWidget)

        row += 1
        tL = Label(self.settingsWidget, 'Target Spectrum display(s)', grid=(row, 0))
        self.targetDisplaysWidget = ListCompoundWidget(self.settingsWidget,
                                                       grid=(row, 1), vAlign='top', hAlign='left',
                                                       vPolicy='minimum', orientation='top',
                                                       labelText='',  # don't use this label, offsets the layout
                                                       tipText='Show +Target spectra in this displays(s)',
                                                       texts=[],
                                                       defaults=[]
                                                       )
        self.targetDisplaysWidget.setMaximumHeight(80)
        self._fillDisplayWidget(self.targetDisplaysWidget)

        row += 1
        self.engineLabel = Label(self.settingsWidget, 'Binding Score:', grid=(row, 0))
        self.tableEngineRadioButtons = RadioButtons(parent=self.settingsWidget,
                                                    texts=['QBind_Ratio',
                                                           ],
                                                    direction='v',
                                                    selectedInd=0,
                                                    callback=None,
                                                    objectName='compareMode',
                                                    grid=(row, 1))
        self.tableEngineRadioButtons.setEnabled(False)

        row += 1
        self.autoUpdateLabel = Label(self.settingsWidget, 'Auto Update Scores on peak change:', grid=(row, 0))
        self.autoUpdateCheckBox = CheckBox(self.settingsWidget, checked=True, grid=(row, 1))
        self.autoUpdateCheckBox.setEnabled(False)

        row += 1
        self.refreshLabel = Label(self.settingsWidget, 'Refresh Scores:', grid=(row, 0))
        self.updateButton = Button(parent=self.settingsWidget,
                                   text='',
                                   icon=Icon('icons/update'),
                                   callback=self.updateAll,
                                   hAlign='r',
                                   grid=(row, 1))

        self.updateButton.setFixedHeight(25)
        self.updateButton.setFixedWidth(25)
        self.settingsWidget.getLayout().setAlignment(QtCore.Qt.AlignTop)
        self._updateDataSetPulldown(self.controlDataSetPulldown, groupType=mv.Control)
        self._updateDataSetPulldown(self.targetDataSetPulldown, groupType=mv.Target)

    def _fillDisplayWidget(self, widget):
        ll = ['> select-to-add <'] + [display.pid for display in self.mainWindow.spectrumDisplays]
        widget.pulldownList.setData(texts=ll)

    def _updateDataSetPulldown(self, pulldown, groupType, datasets=None, selectObj=None, doCallback=True):
        if not datasets:
            datasets = hLib._getScreeningDatatables(self.project)
        if not selectObj:
            selectObj = pulldown.getSelected()

        texts = [x.name for x in datasets]
        objects = datasets
        pulldown.setData(texts=texts,
                         headerText=SELECT,
                         headerEnabled=False,
                         objects=objects)
        if not doCallback:
            with pulldown.blockWidgetSignals(recursive=False, additionalWidgets=[pulldown, ]):
                pulldown.select(selectObj)
        else:
            pulldown.select(selectObj, )

    def _setDataFromPulldown(self, groupType, *args):

        if groupType == mv.Control:
            dataset = self.controlDataSetPulldown.getObject()

            if dataset:
                dataFrame = hLib.getDataFrameFromScreeningDataTable(dataset)
                dataFrame = hLib._removePlaceHolders(dataFrame)
                self._controlDataFrame = dataFrame

        if groupType == mv.Target:
            dataset = self.targetDataSetPulldown.getObject()
            if dataset:
                dataFrame = hLib.getDataFrameFromScreeningDataTable(dataset)
                dataFrame = hLib._removePlaceHolders(dataFrame)
                self._targetDataFrame = dataFrame

    def _selectionOnTable(self, *args):

        selectedRows = self._table.getSelectedObjects() or []
        if len(selectedRows) == 0:
            return
        selectedRow = selectedRows[-1]
        cp0 = selectedRow[CPID0]
        cpx = selectedRow[CPIDX]
        tp0 = selectedRow[TPID0]
        tpx = selectedRow[TPIDX]

        cpk0 = self.project.getByPid(cp0)
        cpkx = self.project.getByPid(cpx)
        tpk0 = self.project.getByPid(tp0)
        tpkx = self.project.getByPid(tpx)
        csp0 = None
        ccspx = None
        tsp0 = None
        tcspx = None

        if cpk0 is not None:
            csp0 = cpk0.spectrum
        if cpkx is not None:
            ccspx = cpkx.spectrum

        if tpk0 is not None:
            tsp0 = tpk0.spectrum
        if tpkx is not None:
            tcspx = tpkx.spectrum

        currentPeaks = []
        self.current.peaks = currentPeaks  # reset
        if csp0 and ccspx:
            controlSpectrumDisplays = self._getDisplays(self.controlDisplaysWidget)
            self._displaySpectra(spectra=[csp0, ccspx], spectrumDisplays=controlSpectrumDisplays, )
            for display in controlSpectrumDisplays:
                if display is not None:
                    _show1DPeaksOnStrip(strip=display.strips[0], peaks=[cpk0, cpkx])
                    currentPeaks += [cpk0, cpkx]

        if tsp0 and tcspx:
            targetSpectrumDisplays = self._getDisplays(self.targetDisplaysWidget)
            self._displaySpectra(spectra=[tsp0, tcspx], spectrumDisplays=targetSpectrumDisplays, )
            for display in targetSpectrumDisplays:
                if display is not None:
                    _show1DPeaksOnStrip(strip=display.strips[0], peaks=[tpk0, tpkx])
                    currentPeaks += [tpk0, tpkx]
        self.current.peaks = currentPeaks

    def _actionOnTable(self, *args):
        pass

    def _getDisplays(self, compoundWidget):
        displays = []
        gids = compoundWidget.getTexts()
        for gid in gids:
            display = self.application.getByGid(gid)
            displays.append(display)
        return list(set(displays))

    def _displaySpectra(self, spectra, spectrumDisplays=[], toggledOffSpectra=[]):
        """
        :param spectra: list of spectra
        :param spectrumDisplays: optional, a list of display where to show the spectra
        :param toggledOffSpectra: optional  a list of spectra to display but keep toggled off
        :return: None
        """
        displays = spectrumDisplays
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
        #  restore preferences
        self.application.preferences.appearance.closeSpectrumDisplayOnLastSpectrum = closeSpectrumDisplayOnLastSpectrum

    def _closeModule(self):
        self._table._close()
        self._peakChangeNotifier.unRegister()
        super()._closeModule()


def main():
    from ccpn.ui.gui.widgets.Application import TestApplication
    from ccpn.ui.gui.widgets.CcpnModuleArea import CcpnModuleArea

    app = TestApplication()
    win = QtWidgets.QMainWindow()
    moduleArea = CcpnModuleArea(mainWindow=None, )
    m = QBindAnalysis(mainWindow=None)
    data = hLib._getMockPeakMatches1D(maxSubstances=20, maxPeaksPerSU=1)
    data2 = hLib._getMockPeakMatches1D(maxSubstances=20, maxPeaksPerSU=1)
    m._dataFrames = [data, data2]
    # suData1 = hLib._getSubstancesMockData(20, 1)
    # suData2 = hLib._getSubstancesMockData(23, 1)
    # suData3 = hLib._getSubstancesMockData(23, 1)
    # suData4 = hLib._getSubstancesMockData(23, 1)

    # m._dataFrames = [suData1, suData2,suData3,suData4,]
    # m.updateAll()

    moduleArea.addModule(m)
    win.setCentralWidget(moduleArea)
    win.resize(1300, 300)
    win.show()
    app.start()

    ## opening from console
    # from ccpn.AnalysisScreen.gui.modules.QBindAnalysis import QBindAnalysis
    # m = QBindAnalysis(mainWindow)
    # mainWindow.moduleArea.addModule(m)
    # cd = mainWindow.moduleArea.modules['Compare Screening Dataset (beta):1']


if __name__ == '__main__':
    main()
