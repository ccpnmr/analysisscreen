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
__modifiedBy__ = "$modifiedBy: Ed Brooksbank $"
__dateModified__ = "$dateModified: 2025-01-07 16:55:48 +0000 (Tue, January 07, 2025) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2020-09-07 10:28:42 +0000 (Mon, September 07, 2020) $"
#=========================================================================================
# Start of code
#=========================================================================================

# import ccpn.core
# ######## gui/ui imports
# from PyQt5 import QtCore, QtGui, QtWidgets
# from ccpn.ui.gui.modules.CcpnModule import CcpnModule
# from ccpn.ui.gui.widgets.Label import Label
# from ccpn.ui.gui.widgets.PulldownList import PulldownList
# from ccpn.ui.gui.widgets.Frame import Frame
# from ccpn.ui.gui.widgets.RadioButtons import RadioButtons
# from ccpn.ui.gui.widgets.GuiTable import GuiTable, _getValueByHeader
# from ccpn.ui.gui.widgets.ButtonList import ButtonList
# from ccpn.ui.gui.widgets.Splitter import Splitter
# from ccpn.ui.gui.widgets.CheckBox import CheckBox
# from ccpn.ui.gui.widgets.DoubleSpinbox import DoubleSpinbox
# from ccpn.ui.gui.widgets import MessageDialog
# from ccpn.ui.gui.widgets.FileDialog import ExcelFileDialog
# from ccpn.ui.gui.widgets.Icon import Icon
# from ccpn.ui.gui.widgets.table.CustomPandasTable import CustomDataFrameTable
# from ccpn.ui.gui.widgets.Column import Column
#
# ######## core imports
# import random
# import pandas as pd
# from math import isnan
# from functools import partial
# from ccpn.util.Logging import getLogger
# from ccpn.util.Common import makeIterableList
# import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
# from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.ConfidenceScoreDataBuilder import ScreenMatchFeatures as smf
# from ccpn.core.lib.Notifiers import Notifier
# from collections import OrderedDict as od
# from collections import defaultdict
# import numpy as np
# from ccpn.util.Path import aPath
#
#
# IX = '#'
# XLSX = '.xlsx'
# DefaultReferenceOverlapTolerance = 0.001
# DefaultTargetOverlapTolerance = 0.005
#
#
# class MatchesTrainingModule(CcpnModule):
#     includeSettingsWidget = True
#     maxSettingsState = 2
#     settingsPosition = 'left'
#     className = 'MatchesTraining'
#
#     def __init__(self, mainWindow, name='Matches Training (beta)', **kwds):
#         super(MatchesTrainingModule, self)
#         CcpnModule.__init__(self, mainWindow=mainWindow, name=name)
#         self.project = None
#         self.mainWindow = None
#         self.application = None
#         self.refSpectrumGroup = None
#         self.tarSpectrumGroup = None
#
#         if mainWindow:
#             self.mainWindow = mainWindow
#             self.project = self.mainWindow.project
#             self.application = self.mainWindow.application
#             self.moduleArea = self.mainWindow.moduleArea
#             self.preferences = self.application.preferences
#             self.current = self.application.current
#             self.setNotifier(self.current, [Notifier.CURRENT], targetName='peaks',
#                              callback=self._selectCurrentPeakCallback,
#                              onceOnly=True)
#         self.screenMatchFeatures = smf()
#         self._data = pd.DataFrame()
#         self._createMainWidgets()
#         self._createSettingsWidgets()
#         self._file = None
#         self.referencePeak = None
#         self.targetPeak = None
#
#     @property
#     def data(self):
#         return self._data
#
#     @data.setter
#     def data(self, dataFrame):
#         """
#         """
#         if IX not in dataFrame.columns:
#             dataFrame.insert(0, IX, list(dataFrame.index + 1))  # needed just to extract the selected row from GUI. Not exported.
#         dataFrame.drop_duplicates(subset=list(dataFrame.columns[1:-1]), keep='last')
#         dataFrame[IX] = list(dataFrame.index + 1)
#         self._data = dataFrame
#         self._updateDataTable()
#
#     def _updateDataTable(self):
#         table = self.trainingTable
#         print('DATA ',self.data)
#         table.setDataFrame(self.data)
#         # self.tableSelectionCallback(None)
#
#     def _changeLabelCallback(self, *args):
#         selIX = self.matchingLabel.getIndex()
#         rows = self.trainingTable.getSelectedObjects()
#         if len(rows)>0:
#             df = rows[-1]
#         if df is not None and not df.empty:
#             rowIx = df[IX]
#             data = self.data
#             indexOnData = data[data[IX] == int(float(rowIx))].index
#             data.loc[indexOnData, smf.Label_ID_Header] = int(selIX)
#             self.data = data
#
#         self.trainingTable.scrollToSelectedIndex()
#         self.matchingLabel.setIndex(int(float(selIX)))  # needs to set this again here
#
#     def tableSelectionCallback(self, *args, **kwargs):
#
#         selectedRows = self.trainingTable.getSelectedObjects() or []
#         if len(selectedRows) == 0:
#             return
#         selectedRow = selectedRows[-1]
#         labelObj =selectedRow[smf.Label_ID_Header]
#         if labelObj is not None:
#             labelID = labelObj
#             try:
#                 if labelID is not None or labelID != 'None':
#                     self.matchingLabel.setIndex(int(float(labelID)))
#             except:
#                 unlikely = self.screenMatchFeatures.labels[0]
#                 rb = self.matchingLabel.getRadioButton(unlikely)
#                 rb.setIcon(Icon('icons/warning'))
#                 self.matchingLabel.set(unlikely)
#
#     def _deleteCurrentRow(self):
#         rows = self.trainingTable.getSelectedObjects()
#         if len(rows)>0:
#             df = rows[-1]
#         if df is not None and not df.empty:
#             rowIx = df[IX]
#             data = self.data
#             data = data[data[IX] != int(float(rowIx))]
#             self.data = data
#             self.trainingTable.selectLastRow()
#
#     def addToData(self):
#         self._addFeaturesFromPeaks(self.referencePeak, self.targetPeak)
#
#     def _selectCurrentPeakCallback(self, data):
#         self._clearIcons()
#         referencePeak, targetPeak = None, None
#         referenceSG, targetSG = self.referenceSGPulldown.getObject(), self.targetSGPulldown.getObject()
#
#         if len(self.current.peaks) == 0:
#             return  # ignore for now
#
#         if self.activeCheckBox.get():
#
#                 for peak in self.current.peaks:
#                     if peak.peakList.spectrum in targetSG.spectra:
#                         targetPeak = peak
#                         self.targetPeakLabel2.set(targetPeak.pid)
#                     if peak.peakList.spectrum in referenceSG.spectra:
#                         referencePeak = peak
#                         self.referencePeakLabel2.set(referencePeak.pid)
#
#         if referencePeak and targetPeak:
#             self.referencePeak = referencePeak
#             self.targetPeak = targetPeak
#             self._addFeaturesFromPeaks(self.referencePeak, self.targetPeak)
#         else:
#             self.targetPeakLabel2.set('')
#             self.referencePeakLabel2.set('')
#             self.matchingLabel.deselectAll()
#             self.trainingTable.clearSelection()
#
#     def _addFeaturesFromPeaks(self, referencePeak, targetPeak):
#         refOvT = self.refOverlapTol.get()
#         tarOvT = self.targOverlapTol.get()
#         newRow = self.screenMatchFeatures.getFeaturesData(referencePeak, targetPeak, refOvT, tarOvT)
#         newRow = self.screenMatchFeatures._guessLabelID(newRow)
#         newRow['ref_pid'] = referencePeak.pid
#         newRow['tar_pid'] = targetPeak.pid
#
#         df = self.data
#         df = df.append(newRow, ignore_index=True)
#         self.data = df
#         # self._testTrainedModel(df)
#
#     def _testTrainedModel(self, df):
#
#         from ccpn.AnalysisScreen.lib.experimentAnalysis.matching import trainingSets
#         import pathlib
#         from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.Classifier import MatchingClassifier, DefaultClassifiersInputs
#
#         trainingFilesPath = aPath(trainingSets.__file__)
#         directory = str(trainingFilesPath.parent)
#         files = list(pathlib.Path(directory).glob('*.xlsx'))
#         testTrainingFile = files[-1]
#         trainingDataset = MatchingClassifier.readTrainingDataset(testTrainingFile)
#         testData = df[df.columns[1:-1]]
#         testLabels = df[df.columns[-1:]]
#         for cl, dd in DefaultClassifiersInputs.items():
#             mc = MatchingClassifier(cl, **dd)
#             mc.setTrainingData(trainingDataset, fit=True)
#             predictions = mc.predict(testData)
#             score = mc.score()
#             print(mc.name, 'predictions:', predictions, 'score', score)
#
#     def _getDefaultFileDir(self):
#         directory = None
#         from ccpn.AnalysisScreen.lib.experimentAnalysis.matching import trainingSets
#
#         targetPath = aPath(trainingSets.__file__)
#         if targetPath is not None:
#             directory = str(targetPath.parent)
#         return directory
#
#     def loadDataFrameFromExcel(self, filePath=None):
#         if not filePath:
#             dial = ExcelFileDialog(self.mainWindow, directory=self._getDefaultFileDir(), acceptMode='select')
#             dial._show()
#             filePath = dial.selectedFile()
#         path = aPath(filePath)
#         if path.asString().endswith(XLSX):
#             try:
#                 df = pd.read_excel(path)
#                 self.data = df
#                 self._file = path
#                 name = ''.join([x for x in path.name.split(XLSX) if x != XLSX])
#                 self.trainingName.set(name)
#
#             except Exception as E:
#                 MessageDialog.showWarning('Loading Error.', str(E))
#                 getLogger().warning('Loading excel error.')
#         else:
#             MessageDialog.showWarning('Loading Error.', 'No File found. Use only .xlsx files')
#
#     def save(self):
#         if self._file:
#             df = self.data
#             df.to_excel(self._file)
#         else:
#             MessageDialog.showWarning('Saving Error.', 'No File found. Export first to ' + XLSX)
#
#     def exportDataFrameToExcel(self, filePath=None):
#         if not filePath:
#             name = self.trainingName.get() + XLSX
#             saveDialog = ExcelFileDialog(self.mainWindow, selectFile=name,
#                                          directory=self._getDefaultFileDir(),
#                                          fileFilter=XLSX,
#                                          acceptMode='save'
#                                          )
#             saveDialog._show()
#             filePath = saveDialog.selectedFile()
#         if not str(filePath).endswith(XLSX):
#             filePath += XLSX
#         df = self.data
#         df.drop(columns=[IX], inplace=True)
#         # df.drop_duplicates()
#         df.to_excel(str(filePath))
#         self._file = str(filePath)
#         name = ''.join([x for x in aPath(filePath).name.split(XLSX) if x != XLSX])
#         self.trainingName.set(name)
#
#     def _createMainWidgets(self):
#         self.mainWidget.setContentsMargins(5, 5, 5, 5)
#         self.vBarTableSplitter = Splitter(horizontal=True)  # Vertical
#         self.leftFrame = Frame(self.mainWidget, setLayout=True)
#         self.rightFrame = Frame(self.mainWidget, setLayout=True)
#         self.vBarTableSplitter.addWidget(self.leftFrame)
#         self.vBarTableSplitter.addWidget(self.rightFrame)
#         self.vBarTableSplitter.setStretchFactor(0, 1)
#         self.mainWidget.getLayout().addWidget(self.vBarTableSplitter)
#         self.mainWidget.getLayout().setAlignment(QtCore.Qt.AlignTop)
#         self.leftFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
#         self.rightFrame.getLayout().setAlignment(QtCore.Qt.AlignTop)
#
#         row = 0
#         self.activeLabel = Label(self.rightFrame, 'Active', grid=(row, 0))
#         self.activeCheckBox = CheckBox(self.rightFrame, checked=True, grid=(row, 1))
#         row += 1
#         self.sgNameLabel = Label(self.rightFrame, 'Reference SG', grid=(row, 0))
#         self.referenceSGPulldown = PulldownList(self.rightFrame, grid=(row, 1))
#         self._populateSG(self.referenceSGPulldown, index=1)
#         row += 1
#         self.sgNameLabel2 = Label(self.rightFrame, 'Target SG', grid=(row, 0))
#         self.targetSGPulldown = PulldownList(self.rightFrame, grid=(row, 1))
#         self._populateSG(self.targetSGPulldown, index=2)
#         row += 1
#         self.trainingNameLabel = Label(self.rightFrame, 'Training Name', grid=(row, 0))
#         self.trainingName = Label(self.rightFrame, 'None', grid=(row, 1))
#         row += 1
#         self.referencePeakLabel1 = Label(self.rightFrame, 'Reference Peak', grid=(row, 0))
#         self.referencePeakLabel2 = Label(self.rightFrame, '', grid=(row, 1))
#         row += 1
#         self.targetPeakLabel1 = Label(self.rightFrame, 'Target Peak', grid=(row, 0))
#         self.targetPeakLabel2 = Label(self.rightFrame, '', grid=(row, 1))
#
#         row += 1
#         self.scoreLabel = Label(self.rightFrame, 'Matching Label', grid=(row, 0))
#         self.matchingLabel = RadioButtons(self.rightFrame, self.screenMatchFeatures.labels,
#                                           callback=self._changeLabelCallback, direction='v', grid=(row, 1))
#         self.matchingLabel.deselectAll()
#         row += 1
#         self.confirmButtons = ButtonList(self.rightFrame,
#                                          texts=['Delete', 'Add to data'],
#                                          callbacks=[self._deleteCurrentRow,
#                                                     self.addToData],
#                                          direction='h', grid=(row, 0),
#                                          gridSpan=(1, 2))
#
#         row += 1
#         self.exportButtons = ButtonList(self.rightFrame,
#                                          texts=['Save', 'Export', 'Load'],
#                                          callbacks=[
#                                                     self.save,
#                                                     self.exportDataFrameToExcel,
#                                                     self.loadDataFrameFromExcel],
#                                          direction='h', grid=(row, 0),
#                                          gridSpan=(1,2))
#         #table
#         self.trainingTable = CustomDataFrameTable(self.leftFrame,
#                                       mainWindow=self.mainWindow,
#                                       actionCallback=None,
#                                       selectionCallback=self.tableSelectionCallback,
#                                       enableExport=False, enableDelete=False, enableSearch=False,
#                                       grid=(0, 0))
#
#         columns =    [
#             Column(headerText='Sub', getValue='sub_pid', rawDataHeading='sub_pid'),
#             Column(headerText='Ref', getValue='ref_pid', rawDataHeading='ref_pid'),
#             Column(headerText='Tar', getValue='tar_pid', rawDataHeading='tar_pid'),
#                          ]
#         columns += [Column(headerText=name, getValue=name, rawDataHeading=name, columnWidth=50) for name in smf._dataFrame.columns]
#
#         self.trainingTable._columnDefs.setColumns(columns)
#
#     def _populateSG(self, pulldown, index=0):
#         if self.project:
#             sgs = self.project.spectrumGroups
#             pulldown.setData(texts=[sg.pid for sg in sgs], objects=sgs, index=index)
#
#     def _clearIcons(self):
#         for rb in self.matchingLabel.radioButtons:
#             rb.setIcon(QtGui.QIcon())
#
#     def _createSettingsWidgets(self):
#         self.settingsWidget.setContentsMargins(5, 5, 5, 5)
#         row = 0
#
#         self.overlapsLabel = Label(self.settingsWidget, 'Reference overlaps Tolerance', grid=(row, 0))
#         self.refOverlapTol = DoubleSpinbox(self.settingsWidget, DefaultReferenceOverlapTolerance, decimals=4, grid=(row, 1))
#         row += 1
#         self.targOverlapsLabel = Label(self.settingsWidget, 'Target overlaps Tolerance', grid=(row, 0))
#         self.targOverlapTol = DoubleSpinbox(self.settingsWidget, DefaultTargetOverlapTolerance, decimals=4, grid=(row, 1))
#         row += 1
#
#
# from ccpn.ui.gui.widgets.CcpnModuleArea import CcpnModuleArea
#
# # moduleArea = mainWindow.moduleArea
# # m = MatchesTrainingModule(mainWindow)
# # moduleArea.addModule(m)
#
# # if __name__ == '__main__':
# #     def _testData():
# #         data = np.random.rand(1000, 7).tolist()
# #         df = pd.DataFrame(data, columns=smf._dataFrame.columns)
# #         return df
# #
# #
# #     from ccpn.ui.gui.widgets.Application import TestApplication
# #
# #
# #     app = TestApplication()
# #     win = QtWidgets.QMainWindow()
# #     moduleArea = CcpnModuleArea(mainWindow=None, )
# #     m = MatchesTrainingModule(mainWindow=None)
# #     m.data = _testData()
# #
# #     moduleArea.addModule(m)
# #     win.setCentralWidget(moduleArea)
# #     win.resize(1300, 300)
# #     win.show()
# #     app.start()
#
#     # ## opening from console
#     # from ccpn.AnalysisScreen.gui.modules.MatchesTraining import MatchesTrainingModule
#     # m = MatchesTrainingModule(mainWindow)
#     # mainWindow.moduleArea.addModule(m)
