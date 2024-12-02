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
__dateModified__ = "$dateModified: 2024-12-02 17:02:44 +0000 (Mon, December 02, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2017-04-07 10:28:42 +0000 (Fri, April 07, 2017) $"
#=========================================================================================
# Start of code
#=========================================================================================

import numpy as np
import pandas as pd
from ccpn.util.Common import percentage
from functools import partial
from PyQt5 import QtCore, QtGui, QtWidgets
from ccpn.AnalysisScreen.lib.MixturesGeneration import _getCompounds, _createSamples
from ccpn.AnalysisScreen.lib.SimulatedAnnealing import calculateOverlapCount, scoreMixture
from ccpn.AnalysisScreen.gui.modules.MixtureOptimisation import MixtureOptimisation
from ccpn.ui.gui.modules.CcpnModule import CcpnModule
from ccpn.ui.gui.widgets.Button import Button
from ccpn.ui.gui.widgets.CompoundView import CompoundView
from ccpn.ui.gui.widgets.ListWidget import ListWidget
from ccpn.ui.gui.widgets.Menu import Menu
from ccpn.ui.gui.widgets.ScrollArea import  ScrollArea
from ccpn.ui.gui.lib.GuiStrip1d import GuiStrip1d
from ccpn.util.Logging import getLogger
from ccpn.ui.gui.widgets.table.CustomPandasTable import CustomDataFrameTable
from ccpn.ui.gui.widgets.Column import Column
import  ccpn.AnalysisScreen.lib.MixturesExporter as MixtureExporter
from ccpn.ui.gui.widgets.ButtonList import ButtonList
from ccpn.ui.gui.widgets.Frame import Frame,ScrollableFrame
from ccpn.ui.gui.widgets.RadioButtons import RadioButtons
from ccpn.ui.gui.widgets.LineEdit import LineEdit
from ccpn.ui.gui.widgets.Icon import Icon
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.widgets.PulldownList import PulldownList
from ccpn.ui.gui.popups.ExportDialog import ExportDialogABC
from ccpn.util.Path import aPath
from ccpn.ui.gui.widgets.Splitter import Splitter
from ccpn.ui.gui.widgets.Tabs import Tabs

green = QtGui.QColor('Green')
red = QtGui.QColor('Red')
yellow = QtGui.QColor('yellow')
DefaultMinimalDistance = 0.01  #ppm

SubstanceName = 'SubstanceName'
SampleName = 'SampleName'
SamplePid = 'SamplePid'
PeakPid = 'PeakPid'
SpectrumName = 'SpectrumName'
ppmPosition = 'ppmPosition'
LineWidth = 'LineWidth'
Height = 'Height'
Volume = 'Volume'
Annotation = 'Annotation'
FigureOfMerit = 'figureOfMerit'
Comment = 'Comment'

PlateIdentifier = 'plateIdentifier'
ComponentsCount = 'componentsCount'
OverlapsCount = 'overlapsCount'
OverlapScore = 'overlapScore'
ExtraPropertyOverlapScore = 'ExtraPropertyOverlapScore'

class MixtureAnalysis(CcpnModule):
    """Creates a module to analyse the mixtures"""

    includeSettingsWidget = False
    maxSettingsState = 2
    className = 'MixtureAnalysis'

    def __init__(self, mainWindow, name='Mixture Analysis', samples=None, minimalDistance=None):
        super(MixtureAnalysis, self)

        #This allows opening the popup for graphical tests
        self.project = None
        CcpnModule.__init__(self, mainWindow=mainWindow, name=name)
        if mainWindow is not None:
            self.mainWindow = mainWindow
            self.project = self.mainWindow.project
            self.application = self.mainWindow.application
            self.moduleArea = self.mainWindow.moduleArea
            self.preferences = self.application.preferences
            self.current = self.application.current

        self.samples = samples or []

        if minimalDistance is None:
            minimalDistance = DefaultMinimalDistance
        self.minimalDistance = minimalDistance

        ######## ======== Icons ====== ########
        self.settingIcon = Icon('icons/configure')
        self.exportIcon = Icon('icons/export')

        ######## ======== Set Main Layout ====== ########


        ######## ======== Set Secondary Layout ====== ########
        self.frameA = Frame(self.mainWidget, setLayout=True)
        self.frameB = Frame(self.mainWidget, setLayout=True)


        ######## ======== Create widgets ====== ########
        self._createSettingGroup()
        self._scoringTable()

        ######## ======== Set Tabs  ====== ########
        self.tabWidget = Tabs(self.frameB, grid=(0,0))


        self.vBarTableSplitter = Splitter(horizontal=True)  # Vertical

        self.vBarTableSplitter.addWidget(self.frameA)
        self.vBarTableSplitter.addWidget(self.frameB)
        self.vBarTableSplitter.setStretchFactor(0, 1)
        self.mainWidget.getLayout().addWidget(self.vBarTableSplitter)

        ######## ======== Create 1thTab with peak Table and Molecule view  ====== ########
        self.tabPeaksMolecule = Frame(None, setLayout=False)
        self.tabPeaksMoleculeLayout = QtWidgets.QGridLayout()
        self.tabPeaksMolecule.setLayout(self.tabPeaksMoleculeLayout)
        self.tabWidget.addTab(self.tabPeaksMolecule, 'Components peaks')
        self.toolBarComponents = QtWidgets.QToolBar()
        self.tabPeaksMoleculeLayout.addWidget(self.toolBarComponents, 0, 0, 1, 0)

        ######## ========  Create 2ndTab with multiple Molecule view ====== ########
        self.tabMoleculeView = Frame(None, setLayout=False)
        self.tabMoleculeViewLayout = QtWidgets.QHBoxLayout()
        self.tabMoleculeView.setLayout(self.tabMoleculeViewLayout)
        self.scrollArea = ScrollArea(self, setLayout=True)
        self.scrollArea.setWidgetResizable(True)
        self.scrollArea.setWidget(self.tabMoleculeView)
        self.tabWidget.addTab(self.scrollArea, 'Components structure')
        self._tableComponentPeaks()

        ######## ========  Create 3thTab with Components Info ====== ########
        self.tabMoleculeInfo = Frame(None, setLayout=False)
        self.tabMoleculeInfoLayout = QtWidgets.QVBoxLayout()
        self.tabMoleculeInfo.setLayout(self.tabMoleculeInfoLayout)
        self.tabWidget.addTab(self.tabMoleculeInfo, 'Components Info')
        self._widgetsTabComponentsInfo()

        ######## ========  Create 4thTab Mixtures Management ====== ########
        self.tabMixturesManagement = Frame(None, setLayout=False)
        self.tabMixturesManagementLayout = QtWidgets.QGridLayout()
        self.tabMixturesManagement.setLayout(self.tabMixturesManagementLayout)
        self.tabWidget.addTab(self.tabMixturesManagement, 'Mixtures Editing')
        self._mixtureManagementWidgets()

        # make selections
        self.tabWidget.setCurrentIndex(2)
        self.scoringTable.selectRow(0)

    def setMinimalDistanceForNewMixtures(self, value):
        self.minimalDistance = value

    def _getVirtualSamples(self):
        """ Returns spectra mixtures (virtual samples) across all project sample if not already defined on init """
        samples = []
        if self.samples:

            samples = self.samples
        else:
            if self.project is not None:
                if len(self.project.samples) > 0:
                    samples = self.project.samples
        samples = [sa for sa in samples if sa is not None and sa.isVirtual]
        return samples

    """######## ======== Scoring and Selection Table ====== ########"""

    def _scoringTable(self):
        """ Fills the first table on the module with the virtual sample information """

        columns = [
                   Column('Name', SampleName),
                   Column('Pid', SamplePid, isHidden=True),
                   Column('PlateIdentifier', 'plateIdentifier' ),
                   Column('Components Count', 'componentsCount',  format='%.0f' ),
                   Column('Overlaps Count', 'overlapsCount',  format='%.0f'),
                   Column('Overlap Score', 'overlapScore'),
                   # Column('MW Overlap count', 'ExtraPropertyOverlapScore'),
                   ]

        df = self.getSamplesAsDataFrame()
        self.scoringTable = CustomDataFrameTable(self.frameA, dataFrame=df,
                                                 columns=columns,
                                                 selectionCallback=self._tableSelection,
                                                 multiSelect=False,
                                                 grid=(1,0), gridSpan=(1,2))
        # self.scoringTable.setFixedWidth(400)

    def _tableSelection(self,  *args, **kwargs):
        """ For each row of the scoring table all the module information are refreshed """
        sample = self._getSelectedSample()
        if sample is None:
            return
        self._createPeakList(sample)
        self._displayMixture(sample)
        self.mixturePeakTable.selectRow(0)
        self._displayMolecules(sample)
        self._displayMixturesInfo(sample)
        self._populatePullDownSelection()
        self._populateLeftListWidget()
        self.rightListWidget.clear()
        self._selectAnOptionState()

    """ ######## ======== First Tab properties ====== ########   """

    def _tableComponentPeaks(self, ):
        """ This creates the peak table in the first tab"""
        self.peakListObjects = []

        columns = [
                   Column('Sample', SampleName),
                   Column('Substance', SubstanceName),
                   Column('Spectrum', SpectrumName),
                   Column('Ppm Position', ppmPosition,  format='%.3f' ),
                   Column('LineWidth', LineWidth, format='%.3f'),
                   Column('Height', Height, format='%.3f'),
                   Column('Annotation', Annotation),
                   Column('Merit', FigureOfMerit),
                   Column('Comment', Comment),
                   Column('PeakPid', PeakPid),
            ]

        self.mixturePeakTable = CustomDataFrameTable(self, columns=columns,
                                                     selectionCallback=self._peakTableSelection,
                                                     )
        self.tabPeaksMoleculeLayout.addWidget(self.mixturePeakTable, 1, 0)


    def _peakTableSelection(self, *args, **kwargs):
        selected = self.mixturePeakTable.getSelectedObjects()
        pids = [series[PeakPid] for series in selected]
        objs = self.project.getByPids(pids)
        if len(objs)>0:
            self.current.peaks = objs
            self._navigateToPeak(objs[-1])

    def _getPeaksInMixture(self, sample, plIndex = -1):
        """ Get all  peaks from the referenceSpectra in a sample using the link
        sample.sampleComponent.substance.referenceSpectra"""

        spectra = sample.getSampleComponentsSpectra()
        peaks = [pk for sp in spectra for pk in sp.peakLists[plIndex].peaks]
        return peaks

    def getSamplesAsDataFrame(self):

        samples = self._getVirtualSamples()
        df = pd.DataFrame()
        for ix, sample in enumerate(samples, start=1):
                df.loc[ix, f'{SampleName}'] = sample.name
                df.loc[ix, f'{SamplePid}'] = sample.pid
                df.loc[ix, f'{PlateIdentifier}'] = sample.plateIdentifier
                df.loc[ix, f'{ComponentsCount}'] = int(len(sample.sampleComponents))
                df.loc[ix, f'{OverlapsCount}'] = int(sample.spectralOverlapCount)
                df.loc[ix, f'{OverlapScore}'] = sample.spectralOverlapScore
                # df.loc[ix, f'{ExtraPropertyOverlapScore}'] = sample.substancePropertyOverlapCount
        return df

    def _navigateToPeak(self, peak):

        strip = self.current.strip
        if not strip:
            return
        x = peak.position[0]
        y = peak.height
        xRange = [x - 0.5, x + 0.5]
        yfPerc = percentage(30, y)
        yRange = [0-yfPerc/2,  y+yfPerc]
        strip.zoom(xRange, yRange)


    def _getDataFrameForMixturePeaks(self, peaks):

        df = pd.DataFrame()
        for ix, peak in enumerate(peaks, start=1):
            if len(peak.spectrum.referenceSubstances)==0:
                return df
            su = peak.spectrum.referenceSubstances[-1]
            if su is not None:
                df.loc[ix, f'{SubstanceName}'] = su.name
                sa = su.sampleComponents[-1].sample
                df.loc[ix, f'{SampleName}'] = sa.name
                df.loc[ix, f'{SpectrumName}'] = peak.spectrum.name
                df.loc[ix, f'{ppmPosition}'] = peak.position[0]
                df.loc[ix, f'{LineWidth}'] = peak.lineWidths[0]
                df.loc[ix, f'{Height}'] = peak.height
                df.loc[ix, f'{Volume}'] = peak.volume
                df.loc[ix, f'{FigureOfMerit}'] = peak.figureOfMerit
                df.loc[ix, f'{Comment}'] = peak.comment
                df.loc[ix, f'{PeakPid}'] = peak.pid
        return df

    def _createPeakList(self, sample):

        peaks = self._getPeaksInMixture(sample)
        df = self._getDataFrameForMixturePeaks(peaks)
        self.mixturePeakTable.setDataFrame(df)

    def _createButtons(self, sample):
        """ This creates buttons according with how many spectra are inside the mixture. """
        self.toolBarComponents.clear()
        for sampleComponent in sample.sampleComponents:
            if sampleComponent.substance is not None:
                if len(sampleComponent.substance.referenceSpectra) > 0:
                    spectrum = sampleComponent.substance.referenceSpectra[0]
                else:
                    spectrum = self.project.getByPid('SP:' + str(sampleComponent.substance.name))
                if spectrum is not None:
                    self.componentButton = Button(self, text=spectrum.id)  #,toggle=True)
                    self.componentButton.clicked.connect(partial(self._toggleComponentButton, spectrum, sample, self.componentButton))
                    # self.componentButton.setChecked(False)
                    self.componentButton.setFixedHeight(40)
                    self.toolBarComponents.addWidget(self.componentButton)

    def _toggleComponentButton(self, spectrum, sample, componentButton):
        """  Toggling the component button will populate the peak table and display the molecule on compoundViewer """

        self.mainWindow.clearMarks()
        pressedButton = self.sender()

        buttons = []
        for item in pressedButton.parent().children():
            if hasattr(item, 'callback'):
                if item != componentButton:
                    buttons.append(item)

        for peakList in spectrum.peakLists:
            self.peakListObjects.append(peakList.peaks)

            self.mixturePeakTable.setDataFrame(self.peakListObjects[-1])

        for sampleComponent in sample.sampleComponents:
            if sampleComponent.substance is not None:
                if len(sampleComponent.substance.referenceSpectra) > 0:
                    if sampleComponent.substance.referenceSpectra[0] == spectrum:
                        smiles = sampleComponent.substance.smiles
                        if smiles is not None:
                            self.compoundView = CompoundView(self, smiles=smiles, preferences=self.preferences)
                            self.tabPeaksMoleculeLayout.addWidget(self.compoundView, 1, 1)
                            self.compoundView.resetView()

    """ ######## ======== Second Tab properties (Multiple Compound View ====== ########   """

    def _displayMolecules(self, sample):
        """  displays the molecules on compoundViewers """
        self._clearTabMoleculeView(sample)

        for component in sample.sampleComponents:
            if component.substance is not None:
                chemicalName = (''.join(str(x) for x in component.substance.synonyms))

                smiles = component.substance.smiles
                if smiles is not None:
                    self.compoundViewTab2 = CompoundView(self, smiles=smiles, preferences=self.preferences)
                    self.compoundViewTab2.setMaximumWidth(180)
                    self.tabMoleculeViewLayout.addWidget(self.compoundViewTab2)
                    self.compoundViewTab2.resetView()

    def _clearTabMoleculeView(self, sample):
        """ Delete all the buttons if a different mixture is selected on the scoring table """
        layout = self.tabMoleculeViewLayout
        items = [layout.itemAt(i) for i in range(layout.count())]
        if len(items) > 0:
            for item in items:
                item.widget().deleteLater()

    """ ######## ======== 3Th Tab properties ====== ########   """

    def _widgetsTabComponentsInfo(self):
        """ creates a table with the relevant information about the substances/component in the mixture """
        columns = [
                        Column('Name', 'Substance', rawDataHeading='Substance'),
                        Column('logP', 'logPartitionCoefficient',rawDataHeading='logPartitionCoefficient'),
                        Column('psa', 'polarSurfaceArea',rawDataHeading='polarSurfaceArea'),
                        Column('H acceptors', 'hBondAcceptorCount',rawDataHeading='hBondAcceptorCount'),
                        Column('H donors', 'hBondDonorCount',rawDataHeading='hBondDonorCount'),
                        Column('MW', 'molecularMass',rawDataHeading='molecularMass')
                        ]

        self.sampleInfoTable = CustomDataFrameTable(self,  columns=columns,
                                                    selectionCallback=self._subtanceTableSelection,
                                                    )
        self.tabMoleculeInfoLayout.addWidget(self.sampleInfoTable)


    def _subtanceTableSelection(self, *args, **kwargs):
        getLogger().debug('Selection for substance table not yet implemented')
        pass

    def _displayMixturesInfo(self, sample):
        """ fill the  sampleInfoTable  """

        df = sample.getLinkedSubstanceAsDataFrame()
        self.sampleInfoTable.setDataFrame(df)

    """ ###### ==== Fourth Tab properties (mixtureManagement) === ####
      This tab is made by two widget lists. Each widget list has the spectra present in the respective mixture.
      Left mixture is the selected on the scoring table. A pullDown lets select to create a new empty mixture or pick an other
      from the project.
      Moving spectra across by drag and drop allows the users to recreate manually the mixtures."""

    def _mixtureManagementWidgets(self):
        """ creates all the widgets present in the mixture Management tab """
        currentMixture =  sample = self._getSelectedSample()
        self.contextMenu = Menu('', self, isFloatWidget=True)
        self.contextMenu.addItem("", callback=None)
        self.leftListWidget = ListWidget(self, contextMenu=False, copyDrop=False)

        self.rightListWidget = ListWidget(self, contextMenu=False, copyDrop=False)
        self.calculateButtons = ButtonList(self, texts=['Reset', 'Predict', 'Apply'],
                                           callbacks=[self._resetMixtureScore, self._predictScores, self._createNewMixture],
                                           tipTexts=[None, 'CLick to predict new mixtures', None], direction='h', hAlign='r')

        self.applyButtons = ButtonList(self, texts=['Cancel'],
                                       callbacks=[self._resetInitialState],
                                       tipTexts=[None], direction='h', hAlign='r')
        self.warningLabel = Label(self, 'Cancel or Apply to continue')

        self.pullDownSelection = PulldownList(self, )
        self.leftMixtureLineEdit = LineEdit(self, '')
        self.rightMixtureLineEdit = LineEdit(self, '')
        self.rightListWidget.setAcceptDrops(True)
        self.leftListWidget.setAcceptDrops(True)

        self.tabMixturesManagementLayout.addWidget(self.pullDownSelection, 0, 1)
        self.tabMixturesManagementLayout.addWidget(self.leftMixtureLineEdit, 1, 0)
        self.tabMixturesManagementLayout.addWidget(self.rightMixtureLineEdit, 1, 1)
        self.tabMixturesManagementLayout.addWidget(self.leftListWidget, 2, 0)
        self.tabMixturesManagementLayout.addWidget(self.rightListWidget, 2, 1)
        self.tabMixturesManagementLayout.addWidget(self.calculateButtons, 3, 1)
        self.tabMixturesManagementLayout.addWidget(self.warningLabel, 3, 0)
        self.tabMixturesManagementLayout.addWidget(self.applyButtons, 3, 1)

        self.leftMixtureLineEdit.editingFinished.connect(self._changeLeftMixtureName)
        self.rightMixtureLineEdit.editingFinished.connect(self._changeRightMixtureName)

        self.calculateButtons.buttons[2].setEnabled(False)

        self._disableRecalculateButtons()
        self.applyButtons.hide()
        self.warningLabel.hide()
        self.leftListWidget.contextMenuItem = 'Not Implemented Yet'

    def _populateLeftListWidget(self):
        """ fills the left widget with spectra scores from the selected mixture on the scoring table """
        sample = self._getSelectedSample()
        self.leftListWidget.clear()
        if sample is not None:
            self.leftMixtureLineEdit.setText(str(sample.name))
            color = QtGui.QColor('Red')
            header = QtWidgets.QListWidgetItem(str(sample.pid))
            header.setFlags(QtCore.Qt.NoItemFlags)
            # header.setTextColor(color)
            self.leftListWidget.addItem(header)
            for sampleComponent in sample.sampleComponents:
                if sampleComponent.substance is not None:
                    if len(sampleComponent.substance.referenceSpectra) > 0:
                        spectrum = sampleComponent.substance.referenceSpectra[0]
                        if spectrum is not None:
                            item = QtWidgets.QListWidgetItem(str(spectrum.pid) + ' Single Score = ' + str(sampleComponent.spectralOverlapScore))
                            self.leftListWidget.addItem(item)

                #   self.leftListWidget.addItem(item)
        self.rightListWidget.dropped.connect(self._itemsDropped)
        self.leftListWidget.dropped.connect(self._itemsDropped)

        # self.connect(self.rightListWidget, QtCore.SIGNAL("dropped"), self._itemsDropped)
        # self.connect(self.leftListWidget, QtCore.SIGNAL("dropped"), self._itemsDropped)
        self.leftListWidget.currentItemChanged.connect(self._itemClicked)

    def _getSelectedSample(self):
        """ Get the sample object from the selected row in the scoring table"""
        selectedSeries = self.scoringTable.getSelectedObjects()
        if len(selectedSeries) == 0 or selectedSeries is None:
            return
        lastSelectedSerie = selectedSeries[-1]
        pid = lastSelectedSerie[SamplePid]
        sample = self.project.getByPid(pid)
        return sample

    def _populatePullDownSelection(self):
        """ fills the pulldown with the mixtures on the project (excludes the one already selected on the left listWidget)  """
        currentMixture =  self._getSelectedSample()
        self.dataPullDown = ['Select An Option', 'New empty mixture']
        for mixture in self._getVirtualSamples():
            if mixture.name != currentMixture.name:
                self.dataPullDown.append(mixture.name)
        self.pullDownSelection.setData(self.dataPullDown)
        self.pullDownSelection.activated[str].connect(self._pullDownSelectionAction)

    def _pullDownSelectionAction(self, selected):
        """ Each selection gives different behaviour on the right listWidget.
         """
        if selected == 'New empty mixture':
            self.rightListWidget.clear()
            self.rightListWidget.setEnabled(True)
            self.leftListWidget.setEnabled(True)
            self.rightMixtureLineEdit.setText('NewMixture')

        if selected == 'Select An Option':
            self._selectAnOptionState()
            self._populateLeftListWidget()
            self.rightListWidget.setEnabled(False)
            self.leftListWidget.setEnabled(False)

        else:
            sample = self.project.getByPid('SA:' + selected)
            if sample is not None:
                self._populateRightListWidget(sample)
                self.rightListWidget.setEnabled(True)
                self.leftListWidget.setEnabled(True)

    def _populateRightListWidget(self, sample):
        """ fills the right widget with spectra scores from the selected mixture on the pulldown """
        if sample is not None:
            self.rightMixtureLineEdit.setText(str(sample.name))
            self.rightListWidget.clear()
            color = QtGui.QColor('Red')
            header = QtWidgets.QListWidgetItem(str(sample.name))
            header.setFlags(QtCore.Qt.NoItemFlags)
            # header.setTextColor(color)
            self.rightListWidget.addItem(header)
            for sampleComponent in sample.sampleComponents:
                if sampleComponent.substance is not None:
                    if len(sampleComponent.substance.referenceSpectra) > 0:
                        spectrum = sampleComponent.substance.referenceSpectra[0]
                        if spectrum is not None:
                            item = QtWidgets.QListWidgetItem(str(spectrum.pid) + ' Single Score = ' + str(sampleComponent.spectralOverlapScore))
                            self.rightListWidget.addItem(item)
            self.rightListWidget.currentItemChanged.connect(self._getListWidgetItems)

            # self.connect(self.rightListWidget, QtCore.SIGNAL("dropped"), self._itemsDropped)
            self.rightListWidget.dropped.connect(self._itemsDropped)
            self.rightListWidget.currentItemChanged.connect(self._itemClicked)

    def _getListWidgetItems(self):  # to do shorter
        """Get  Spectra from the right ListWidget """
        itemsRightWidgetList = []
        rightSpectra = []
        for index in range(self.rightListWidget.count()):
            itemsRightWidgetList.append(self.rightListWidget.item(index))
        for item in itemsRightWidgetList:
            itemText = item.text()
            text, space, value = itemText.partition(' ')
            rightSpectrum = self.project.getByPid(text)
            if rightSpectrum is not None:
                rightSpectra.append(rightSpectrum)

        """Get Spectra from the left ListWidget """
        itemsLeftWidgetList = []
        leftSpectra = []
        for index in range(self.leftListWidget.count()):
            itemsLeftWidgetList.append(self.leftListWidget.item(index))
        for item in itemsLeftWidgetList:
            itemText = item.text()

            text, space, value = itemText.partition(' ')
            leftSpectrum = self.project.getByPid(text)
            if leftSpectrum is not None:
                leftSpectra.append(leftSpectrum)

        return {'leftSpectra': leftSpectra, 'rightSpectra': rightSpectra}

    def _getListWidgetItemsTest(self, listWidget):
        items = []
        for index in range(listWidget.count()):
            items.append(listWidget.item(index))
        return (items)

    def _deleteComponent(self):
        selected = self.leftListWidget.currentRow()
        self.leftListWidget.takeItem(selected)

    def _deleteMixture(self):
        """ delete the mixture from the project """
        sample = self._getSelectedSample()
        if sample is not None:
            sample.delete()
        self._updateScoringTable()

    def _updateScoringTable(self):
        """ refresh the scoring table """
        df = self.getSamplesAsDataFrame()
        self.scoringTable.setDataFrame(df)

    def _createNewMixture(self):
        """ create new mixtures after the items have been moved across the list widgets or a new empty mixture has been selected """
        getLeftSpectra = self._getListWidgetItems()['leftSpectra']
        getRightSpectra = self._getListWidgetItems()['rightSpectra']

        oldLeftMixture =   self._getSelectedSample()
        oldRightMixture = self._getMixtureFromPullDown()

        leftMixtureName = str(self.leftMixtureLineEdit.text())
        rightMixtureName = str(self.rightMixtureLineEdit.text())
        restoreAttrs = [
             'amount',
             'amountUnit',
             'amountUnits',
             'batchIdentifier',
             'columnNumber',
             'comment',
             'creationDate',
             'ionicStrength',
             'ionicStrengthUnits',
             'isHazardous',
             'pH',
             'plateIdentifier',
             'rowNumber',
             'sampleNumber',
            ]
        oldMixtureProperties = {leftMixtureName:{}, rightMixtureName: {}}

        if self.pullDownSelection.getText() == 'New empty mixture':
            mixtures = {leftMixtureName: self.leftCompounds, rightMixtureName: self.rightCompounds}
            dd = {attr:getattr(oldLeftMixture, attr) for attr in restoreAttrs}
            oldMixtureProperties.update({leftMixtureName:dd} )

            currentSamples = [sa for sa in self.samples if sa != oldLeftMixture]
            if oldLeftMixture is not None:
                oldLeftMixture.delete()
            samples = _createSamples(self.project, mixtures, self.minimalDistance)


        else:
            mixtures = {leftMixtureName: self.leftCompounds, rightMixtureName: self.rightCompounds}
            currentSamples = [sa for sa in self.samples if sa != oldLeftMixture]
            currentSamples = [sa for sa in currentSamples if sa != oldRightMixture]
            leftDd = {attr:getattr(oldLeftMixture, attr) for attr in restoreAttrs}
            oldDd= {attr:getattr(oldRightMixture, attr) for attr in restoreAttrs}
            oldMixtureProperties.update({leftMixtureName: leftDd})
            oldMixtureProperties.update({rightMixtureName: oldDd})
            if oldRightMixture is not None:
                oldRightMixture.delete()
            if oldLeftMixture is not None:
                oldLeftMixture.delete()

            samples = _createSamples(self.project, mixtures, self.minimalDistance)

        for sample in samples:
            oldProperties = oldMixtureProperties.get(sample.name, {})
            try:
                for x, v in oldProperties.items():
                    setattr(sample, x, v)
            except Exception as err:
                getLogger().warning('Error in setting attr in Mixture Editor. %s' % err)

        self.samples = list(set(samples+currentSamples))

        self._confirmNewMixtures()


    def _itemsDropped(self):
        """ Returns the event of dropping data """
        self._changeButtonStatus()

    def _itemClicked(self, item):
        """ mouse left click, return the item clicked"""
        pass

    def _predictScores(self):  # to do
        """ Predict scores before to create a different mixture given the left spectra """
        leftSpectra = self._getListWidgetItems()['leftSpectra']
        self.leftCompounds = _getCompounds(leftSpectra)
        leftComponentsScores = self.temporarySampleComponentsScore(self.leftCompounds, self.minimalDistance)
        # self.leftListWidget.clear()
        header = QtWidgets.QListWidgetItem(
                'Predicted Tot Score' + str(round(scoreMixture(self.leftCompounds, self.minimalDistance), 2)))
        header.setFlags(QtCore.Qt.NoItemFlags)
        # header.set(QtGui.QColor('Red'))
        self.leftListWidget.addItem(header)

        for i in leftComponentsScores:
            self.leftListWidget.addItem(i)

        rightSpectra = self._getListWidgetItems()['rightSpectra']
        self.rightCompounds = _getCompounds(rightSpectra)
        rightComponentsScores = self.temporarySampleComponentsScore(self.rightCompounds, self.minimalDistance)
        self.rightListWidget.clear()

        header = QtWidgets.QListWidgetItem('Predicted Tot Score' + str(round(scoreMixture(self.rightCompounds, self.minimalDistance), 2)))
        header.setFlags(QtCore.Qt.NoItemFlags)
        # header.setTextColor(QtGui.QColor('Red'))
        self.rightListWidget.addItem(header)
        for i in rightComponentsScores:
            self.rightListWidget.addItem(i)

        self.calculateButtons.buttons[1].setEnabled(False)

        self.calculateButtons.buttons[2].setEnabled(True)

    def temporarySampleComponentsScore(self, mixtureCompounds, minDist):
        self.componentsScores = []
        for compound in mixtureCompounds:
            compoundName, compoundPeakList, *extra = compound
            compoundsToCompare = [c[1] for c in mixtureCompounds if c[0] != compoundName]
            overlaped = calculateOverlapCount(compoundPeakList, compoundsToCompare, minDist)

            if overlaped is None:
                self.componentsScores.append(str(compoundName) + ' temp Score= 0')

            else:
                # TODO replace with proper call from simulatedAnnealing file
                try:
                    score = len(overlaped) / len(compoundPeakList)
                except ZeroDivisionError:
                    score = 0
                self.componentsScores.append(str(compoundName) + ' temp Score= ' + str(round(score, 2)))
        return self.componentsScores

    def _temporaryScoringStatus(self):  # to do shorter
        """ Disable all the commands so user is forced to take a decision with the new scoring after a mixture has been recalculated """
        pass


    def _confirmNewMixtures(self):
        """ restore the normal behavior if the buttons """
        self._updateScoringTable()
        self._selectAnOptionState()
        self._populateLeftListWidget()

    def _resetMixtureScore(self):
        """ restore the first scores calculated  """
        self._resetInitialState()

    def _getMixtureFromPullDown(self):
        """ Documentation """
        currentPullDownSelection = self.pullDownSelection.getText()
        mixturePullDown = self.project.getByPid('SA:' + currentPullDownSelection)
        if mixturePullDown is not None:
            return mixturePullDown

    def _resetInitialState(self):
        """ clears up the right listWidget and restores the buttons  """
        for i in range(3):
            self.tabWidget.setTabEnabled(i, True)
        self.pullDownSelection.setEnabled(True)
        self._selectAnOptionState()
        self.calculateButtons.show()
        self._disableRecalculateButtons()
        self.applyButtons.hide()
        self.warningLabel.hide()
        self._populateLeftListWidget()
        self.scoringTable.selectionCallback = self._tableSelection

    def _changeLeftMixtureName(self):
        """ changes the mixture name """
        currentMixture =  self._getSelectedSample()
        if self.leftMixtureLineEdit.isModified():
            currentMixture.rename(self.leftMixtureLineEdit.text())

    def _changeRightMixtureName(self):
        """ changes the mixture name """
        currentPullDownSelection = self.pullDownSelection.getText()
        mixturePullDown = self.project.getByPid(currentPullDownSelection)
        if mixturePullDown is not None:
            if self.rightMixtureLineEdit.isModified():
                mixturePullDown.rename(self.rightMixtureLineEdit.text())

    def _initialLabelListWidgetRight(self):
        """ Creates an initial message on the right ListWidget """
        item = QtWidgets.QListWidgetItem(' Drag and drop items across to calculate the new scores')
        item.setFlags(QtCore.Qt.NoItemFlags)
        self.rightListWidget.addItem(item)

    def _selectAnOptionState(self):
        """ Creates an initial status on the right ListWidget """
        self.pullDownSelection.select('Select An Option')
        self.rightListWidget.clear()
        self.rightListWidget.setEnabled(False)
        self.leftListWidget.setEnabled(False)
        self._initialLabelListWidgetRight()
        self._disableRecalculateButtons()
        self.rightMixtureLineEdit.setText('')

    def _disableRecalculateButtons(self):
        """ disables the buttons until a change occurs  """
        for button in self.calculateButtons.buttons:
            button.setEnabled(False)
            # button.setStyleSheet("background-color:#868D9D; color: #000000")

    def _changeButtonStatus(self):
        """ enables the buttons when a change occurs """
        for button in self.calculateButtons.buttons:
            button.setEnabled(True)
            # if self.colourScheme == 'dark':
            #   button.setStyleSheet("background-color:#535a83; color: #bec4f3")
            # else:
            #  button.setStyleSheet("background-color:#bd8413; color: #fdfdfc")
        self.calculateButtons.buttons[2].setEnabled(False)

    """ ######## ==== Gui Spectrum View properties  ====  ########   """

    def _displayMixture(self, sample):
        """ displays all the spectra present in a mixture """
        strip = self._clearDisplayView()
        if isinstance(strip, GuiStrip1d):
            for sampleComponent in sample.sampleComponents:
                if sampleComponent.substance is not None:
                    if len(sampleComponent.substance.referenceSpectra) > 0:
                        strip.spectrumDisplay.displaySpectrum(sampleComponent.substance.referenceSpectra[0])
                    else:
                        spectrum = self.project.getByPid('SP:' + str(sampleComponent.substance.name))
                        if spectrum is not None:
                            strip.spectrumDisplay.displaySpectrum(spectrum)

    def _clearDisplayView(self):
        """ Deletes all the spectra from the display """
        strip = None
        if self.current.strip is None:
            if len(self.project.strips) > 0:
                strip = self.project.strips[0]
                self.current.strip = strip
                self.current.strip.autoRange()
            else:
                strip = self._openNewDisplay()
        else:
            strip = self.current.strip
        if isinstance(strip, GuiStrip1d):
            display = strip.spectrumDisplay
            display.clearSpectra()
        return strip

    def _openNewDisplay(self):
        """ opens a new spectrum display """

        if len(self.project.spectra) > 0:
            spectrumDisplay = self.mainWindow.newSpectrumDisplay(self.project.spectra[0])
            if len(spectrumDisplay.strips) > 0:
                self.current.strip = spectrumDisplay.strips[0]
                self.current.strip.autoRange()

            return spectrumDisplay


    """ ######## ==== Settings  ====  ########   """

    def _createSettingGroup(self):
        """GroupBox creates the settingGroup"""
        self.settingButtons = ButtonList(self.frameA, texts=['', '', ],
                                         callbacks=[self._exportMixtures, self._openOptimisationModule],
                                         icons=[self.exportIcon, self.settingIcon, ],
                                         tipTexts=['', ''],direction='H',
                                         grid=(0,0))
        self.settingButtons.setMaximumWidth(100)

        # self.settingFrameLayout.setAlignment(QtCore.Qt.AlignLeft)




    def _exportMixtures(self):
        """ Export to file in various formatting styles. See MixturesExporter for more docs."""

        dialog = MixtureExporterPopup(mainWindow=self.mainWindow, samples=self._getVirtualSamples())
        dialog.exec_()


    def _openOptimisationModule(self):
        mixtureOptimisation = MixtureOptimisation(mainWindow=self.mainWindow, virtualSamples=self._getVirtualSamples(),
                                                  mixtureAnalysisModule=self, minimalDistance=self.minimalDistance, )

        mixtureOptimisationModule = self.moduleArea.addModule(mixtureOptimisation, position='bottom')

    def _getMixtureNumberFromName(self, name):

        num = name.split('-')[-1]
        try:
           return int(num)
        except:
            return None



class MixtureExporterPopup(ExportDialogABC):

    FIXEDHEIGHT = True

    def __init__(self, parent=None, mainWindow=None, samples=None, title='Mixture Exporter Popup', **kwds):

        super().__init__(parent=parent, mainWindow=mainWindow, title=title,
                         fileMode='anyFile',
                         acceptMode='export',
                         selectFile=None,
                         **kwds)
        if self.mainWindow:
            self.mainWindow = mainWindow
            self.project = self.mainWindow.project
            self.application = self.mainWindow.application
            self.samples = samples
        else:
            self.mainWindow = None
            self.project = None
            self.application = None
            self.samples = None

    def actionButtons(self):
        self.setOkButton(callback=self._exportToFile, text='Export', tipText='Export the mixtures to file and close dialog')
        self.setCloseButton(callback=self._rejectDialog, text='Close', tipText='Close')
        self.setDefaultButton(ExportDialogABC.CLOSEBUTTON)

    def initialise(self, userFrame):
        """Create the widgets for the userFrame
        """
        # spectrum selection
        self.exportersDict = MixtureExporter.MixtureExportersDict
        fileType = Label(userFrame, 'File type', grid=(0, 0))
        fileTypeOptionNames = list(self.exportersDict.keys())
        exporters = list(self.exportersDict.values())
        tipTexts = [f'{exporter.info}' for exporter in exporters]
        self.fileTypeOptionsRB = RadioButtons(userFrame, texts=fileTypeOptionNames, tipTexts=tipTexts,
                                              direction='v', grid=(0, 1), callback=None, gridSpan=(1, 2))
        userFrame.addSpacer(5, 5, grid=(7, 1), expandX=True, expandY=True)


    def _exportToFile(self):
        self._acceptDialog()
        if self.accepted:
            exporterName = self.fileTypeOptionsRB.get()
            exporterObj = self.exportersDict.get(exporterName, None)
            filePath = self.exitFilename
            if exporterObj is not None:
                exporter = exporterObj(self.project, samples=self.samples, filePath=filePath)
                exporter.toFile(extension='xlsx')



if __name__ == '__main__':
    from ccpn.ui.gui.widgets.Application import newTestApplication


    app = newTestApplication()
    dialog = MixtureExporterPopup()
    dialog.exec_()
