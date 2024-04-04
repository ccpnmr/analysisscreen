#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2023"
__credits__ = ("Ed Brooksbank, Joanna Fox, Victoria A Higman, Luca Mureddu, Eliza Płoskoń",
               "Timothy J Ragan, Brian O Smith, Gary S Thompson & Geerten W Vuister")
__licence__ = ("CCPN licence. See https://ccpn.ac.uk/software/licensing/")
__reference__ = ("Skinner, S.P., Fogh, R.H., Boucher, W., Ragan, T.J., Mureddu, L.G., & Vuister, G.W.",
                 "CcpNmr AnalysisAssign: a flexible platform for integrated NMR analysis",
                 "J.Biomol.Nmr (2016), 66, 111-124, https://doi.org/10.1007/s10858-016-0060-y")
#=========================================================================================
# Last code modification
#=========================================================================================
__modifiedBy__ = "$modifiedBy: Ed Brooksbank $"
__dateModified__ = "$dateModified: 2023-12-01 19:07:02 +0000 (Fri, December 01, 2023) $"
__version__ = "$Revision: 3.2.1 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2017-04-07 10:28:42 +0000 (Fri, April 07, 2017) $"
#=========================================================================================
# Start of code
#=========================================================================================

from collections import OrderedDict
from ccpn.AnalysisScreen.lib.MixturesGeneration import _initialiseMixtures, CommonWellSizes, getAlphanumWellPosition, MODES, mode_SNOM, mode_SNOC
from PyQt5 import QtGui, QtWidgets, QtCore
from ccpn.AnalysisScreen.gui.modules.MixtureAnalysis import MixtureAnalysis
from ccpn.AnalysisScreen.gui.modules.MixtureOptimisation import SimulatedAnnealingWidgets
from ccpn.ui.gui.popups.Dialog import CcpnDialogMainWidget
from ccpn.ui.gui.widgets.ButtonList import ButtonList
from ccpn.ui.gui.widgets.DoubleSpinbox import DoubleSpinbox
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.widgets.Spinbox import Spinbox
from ccpn.ui.gui.widgets.PulldownList import PulldownList
from ccpn.ui.gui.widgets.RadioButtons import RadioButtons
from ccpn.ui.gui.widgets.Slider import SliderSpinBox
from ccpn.ui.gui.widgets.LineEdit import LineEdit
from ccpn.ui.gui.widgets.Icon import Icon
from ccpn.ui.gui.widgets.CheckBox import CheckBox
from ccpn.ui.gui.widgets.Button import Button
from ccpn.ui.gui.widgets.MoreLessFrame import MoreLessFrame
from ccpn.ui.gui.widgets.MessageDialog import showWarning

WellPulldownHeaderText = 'Not defined'
SimulatedAnnealing = 'Simulated Annealing'

_WellSize = 'wellSize'
_WellPlateNumberDigits = 'wellPlateNumberDigits'
_WellPrefix = 'wellPrefix'
_WellSeparator = 'wellSeparator'
_WellPlateStartingNum = 'wellPlateStartingNum'


class MixtureGenerationPopup(CcpnDialogMainWidget):
    """

    """
    FIXEDWIDTH = False
    FIXEDHEIGHT = False

    title = 'Mixture Generation Setup'
    def __init__(self, parent=None, mainWindow=None, title=title,  **kwds):
        super().__init__(parent, setLayout=True, windowTitle=title,
                         size=(300, 300), minimumSize=None, **kwds)

        if mainWindow is None:  #This allows opening the popup for graphical tests
            self.project = None
            self.current = None

        else:
            self.mainWindow = mainWindow
            self.project = self.mainWindow.project
            self.moduleArea = self.mainWindow.moduleArea
            self.application = self.mainWindow.application
            self.generalPreferences = self.application.preferences.general
            self.colourScheme = self.generalPreferences.colourScheme
            self.current = self.application.current

        self.settingIcon = Icon('icons/applications-system')
        self.simulatedAnnealingParams = [OrderedDict([('initialTemp', 100), ('finalTemp', 1), ('max steps', 10),
                                                      ('temp constant', 50), ('cooling method', 'Linear'), ('iteration', 1)])]
        self._createWidgets()

        # enable the buttons
        tipText = 'Generate mixtures and store the information in Samples/SampleComponents objects.'
        self.setOkButton(callback=self._genereteMixture, tipText=tipText, text='Perform', enabled=True)
        self.setCloseButton(callback=self.reject, tipText='Close')
        self.setDefaultButton(CcpnDialogMainWidget.CLOSEBUTTON)

    def _postInit(self):
        # initialise the buttons and dialog size
        super()._postInit()
        self._okButton = self.dialogButtons.button(self.OKBUTTON)
        self.mainWidget.getLayout().setAlignment(QtCore.Qt.AlignTop)

    def _createWidgets(self):

        mode = MODES

        ##
        row = 0
        self.saSettingsLabel = Label(self.mainWidget, 'Simulated Annealing Settings', grid=(row, 0))
        self.saSettingsButton = Button(self.mainWidget, text='', callback=self._showSAsettings, icon=self.settingIcon, grid=(row, 1))
        self.saSettingsButton.setFixedSize(30, 30)
        row += 1
        ##
        self.modeLabel = Label(self.mainWidget, text='Select mode',grid=(row, 0))
        self.modeRadioButtons = RadioButtons(self.mainWidget, texts=mode,
                                             selectedInd=1,
                                             callback=self._modeSelection,
                                             direction='v',
                                             hAlign='l',
                                             tipTexts=None, grid=(row, 1))
        row += 1
        ##
        self.numberLabel = Label(self.mainWidget, text='Select number',grid=(row, 0))
        self.numberSlider = SliderSpinBox(self.mainWidget, value=2, startVal=2, endVal=10000, step=1, bigStep=5, hAlign='l', grid=(row, 1))
        row += 1
        ##
        self.distanceLabel = Label(self.mainWidget, text="Minimal distance between peaks",grid=(row, 0))
        self.ppmDistance = DoubleSpinbox(self.mainWidget, grid=(row, 1))
        self.ppmDistance.setRange(0.00, 10)
        self.ppmDistance.setValue(0.01)
        self.ppmDistance.setSingleStep(0.01)
        self.ppmDistance.setSuffix(" ppm")
        row += 1
        ##
        self.selectSpectraLabel = Label(self.mainWidget, text="Select SpectrumGroup",grid=(row, 0))
        self.selectSpectraPullDown = PulldownList(self.mainWidget, grid=(row, 1))
        self._populatePullDownSelection()
        ##
        row += 1
        tipTextSG = '''Additionally to Samples, for each mixture create a SpectrumGroup containing the relative spectra. 
        SpectrumGroups are also groupped in a new Collection. Note, these can be modified manually from sidebar.
         This option is not recommended when creating many mixtures.'''
        self.createSpectrumGroupsLabel = Label(self.mainWidget, text='Create new SpectrumGroups',grid=(row, 0))
        self.createSpectrumGroupsCheckBox = CheckBox(self.mainWidget, checked=False, tipText=tipTextSG, grid=(row, 1))
        row += 1
        ##
        ### Sample identifier
        row += 1
        _frame = MoreLessFrame(self.mainWidget, name='Well Plate Identifiers',  showMore=False, grid=(row, 0), gridSpan=(1, 2))
        advContentsFrame = _frame.contentsFrame
        advRow = 0
        ##
        self.samplePrefixLabel = Label(advContentsFrame, text="Sample name prefix",grid=(advRow, 0))
        self.samplePrefixLineEdit = LineEdit(advContentsFrame, text='Mixture_', backgroundText='Mixture_',
                                           tipText='Mixture_(number)', grid=(advRow, 1))
        advRow += 1
        ##
        self.wellLabel = Label(advContentsFrame, text="Plate size",grid=(advRow, 0))
        self.wellPullDown = PulldownList(advContentsFrame, texts=list(CommonWellSizes.keys()),
                                         callback=self._updateWellPlateIdPreviewLabel,
                                         index=4, grid=(advRow, 1))

        advRow += 1
        ##
        self.wellPrefixLabel = Label(advContentsFrame, text="Plate identifier prefix",grid=(advRow, 0))
        self.wellPrefixLineEdit = LineEdit(advContentsFrame, text='Mix_', backgroundText='Mix_', grid=(advRow, 1))
        self.wellPrefixLineEdit.textChanged.connect(self._updateWellPlateIdPreviewLabel)

        advRow += 1
        ##
        self.plateStrNumLabel = Label(advContentsFrame, text="Plate starting number", grid=(advRow, 0))
        self.plateStrNum = Spinbox(advContentsFrame, value=1, min=0, max=2147483647,
                                         callback=self._updateWellPlateIdPreviewLabel,
                                         grid=(advRow, 1))
        advRow += 1
        ##
        self.wellDigitFormatLabel = Label(advContentsFrame, text="Plate number digit padding",grid=(advRow, 0))
        self.wellDigitFormatPullDown = PulldownList(advContentsFrame,
                                                    texts=[i for i in range(1,10)],
                                                    tipText='Pad the plate number with zeros on the left',
                                                    callback=self._updateWellPlateIdPreviewLabel,
                                                    index=3, grid=(advRow, 1))
        advRow += 1
        ##
        self.wellIDSeparatorFormatLabel = Label(advContentsFrame, text="Plate-number Well-ID separator", grid=(advRow, 0))
        self.wellIDSeparatorFormatPullDown = PulldownList(advContentsFrame, texts=['.','_','-','|','^'],
                                                          callback=self._updateWellPlateIdPreviewLabel,
                                                          grid=(advRow, 1))
        advRow += 1
        ##
        self.wellPreviewLabel = Label(advContentsFrame, text="Well Plate identifier preview",textColour='green',grid=(advRow, 0))
        self.wellPreview = Label(advContentsFrame, textColour='green', text="", grid=(advRow, 1))
        self._updateWellPlateIdPreviewLabel()
    #     add preview of sample name


    def _getWellPlateIdDict(self):
        wellPlateIdDict = {
                            _WellSize : self.wellPullDown.get(),
                            _WellPlateNumberDigits : self.wellDigitFormatPullDown.get(),
                            _WellPrefix : self.wellPrefixLineEdit.get(),
                            _WellSeparator : self.wellIDSeparatorFormatPullDown.get(),
                            _WellPlateStartingNum : self.plateStrNum.get(),
                            }
        return wellPlateIdDict

    def _updateWellPlateIdPreviewLabel(self, *args):
        """
        Update the preview label, show an example of formatting based on user input.
        :return: 
        """
        wellPlateIdDict = self._getWellPlateIdDict()
        wellSize = wellPlateIdDict.get(_WellSize)
        wellPlateNumberDigits = wellPlateIdDict.get(_WellPlateNumberDigits)
        wellPrefix = wellPlateIdDict.get(_WellPrefix)
        wellSeparator = wellPlateIdDict.get(_WellSeparator)
        wellPlateStartingNum = wellPlateIdDict.get(_WellPlateStartingNum)
        wellValues = getAlphanumWellPosition(wellSize=wellSize)
        firstWell = ''.join([str(i) for i in wellValues[0]])
        plateValue = str(wellPlateStartingNum).zfill(wellPlateNumberDigits)
        previewLabel = f'{wellPrefix}{plateValue}{wellSeparator}{firstWell}'
        self.wellPreview.setText(previewLabel)

    def _modeSelection(self):
        """   """
        selected = self.modeRadioButtons.get()
        callbacks = (self._changeLabelNumberMixtures, self._showNComponents)
        for selection, callback in zip(self.modeRadioButtons.texts, callbacks):
            if selected == str(selection):
                callback()

    def _changeLabelNumberMixtures(self):
        """   """
        self.numberLabel.setText('Select N of Mixtures')

    def _showNComponents(self):
        """   """
        self.numberLabel.setText('Select N of Components')

    def _hideWidgets(self, widgets: []):
        for widget in widgets:
            widget.hide()

    def _showWidgets(self, widgets: []):
        for widget in widgets:
            widget.show()

    def _populatePullDownSelection(self):
        """   """
        self.dataPullDown = ['Select An Option']
        if self.project is not None:
            if len(self.project.spectrumGroups) > 0:
                self.dataPullDown.append('All Spectra')
                for spectrumGroup in self.project.spectrumGroups:
                    self.dataPullDown.append(spectrumGroup.pid)
            self.selectSpectraPullDown.setData(self.dataPullDown)

            self.selectSpectraPullDown.activated[str].connect(self._setPerformButtonStatus)

    def _getPullDownSelectionSpectra(self):
        """   """
        selected = self.selectSpectraPullDown.getText()
        if selected == 'All Spectra':
            spectra = self.project.spectra
            return spectra
        if selected == 'Select An Option':
            return []
        else:
            spectra = self.project.getByPid(selected).spectra
            return spectra


    def _showSAsettings(self):
        self.saPopup = SAsettingPopup(parent=self, project=self.project, params=self.simulatedAnnealingParams[-1])
        self.saPopup.exec_()

    def _getAllParameters(self):
        calculationMethod = SimulatedAnnealing
        simulatedAnnealingParm = self.simulatedAnnealingParams[-1]
        mode = str(self.modeRadioButtons.get())
        number = self.numberSlider.getValue()
        minimalDistance = self.ppmDistance.value()
        sampleName_prefix = self.samplePrefixLineEdit.get()
        spectra = self._getPullDownSelectionSpectra()
        wellPlateIdDict = self._getWellPlateIdDict()
        createSpectrumGroups = self.createSpectrumGroupsCheckBox.get()
        params = OrderedDict((
            ('calculationMethod', calculationMethod),
            ('simulatedAnnealingParm', simulatedAnnealingParm),
            ('mode', mode),
            ('number', number),
            ('minimalDistance', minimalDistance),
            ('spectra', spectra),
            ('sampleName_prefix',sampleName_prefix),
            ('createSpectrumGroups', createSpectrumGroups)
            ))
        params.update(wellPlateIdDict)
        return params

    def _genereteMixture(self):
        """This function gets all the setting given by the user and runs the mixture generation algorithms"""
        params = self._getAllParameters()
        # some error checking before starting
        modeNumber = params.get('number')
        spectra = params.get('spectra')
        if len(spectra)==0:
            showWarning('Warning', 'Please select a SpectrumGroup with spectra')
            return
        if modeNumber > len(spectra):
            showWarning('Error', f'''Not enough Spectra ({len(spectra)}). Reduce the number of components per mixtures or samples''')
            return

        samples = _initialiseMixtures(params)
        self._openMixtureAnalysisModule( samples=samples)
        self.accept()

    def _setPerformButtonStatus(self):
        """ Activetes the perform button if spectra are selected  """
        selected = self.selectSpectraPullDown.getText()
        if selected == 'Select An Option':
            self._okButton.setEnabled(False)
        else:
            self._okButton.setEnabled(True)

    def _openMixtureAnalysisModule(self, samples):
        """   """
        mixtureAnalysis = MixtureAnalysis(samples=samples, minimalDistance=self.ppmDistance.value(), mainWindow=self.mainWindow)
        mixtureAnalysisModule = self.moduleArea.addModule(mixtureAnalysis, position='bottom')




class SAsettingPopup(QtWidgets.QDialog):

    def __init__(self, parent=None, project=None, params=None, **kwds):
        super(SAsettingPopup, self).__init__(parent)
        self.project = project
        self._parent = parent

        i, f, s, k, c, it = list(params.values())
        self.simulatedAnnealingWidgets = SimulatedAnnealingWidgets(i, f, s, k, c, it)
        self._setMainLayout()
        self._setWidgets()
        self._addWidgetsToMainLayout()

        self.setFixedSize(self.sizeHint())

    def _setMainLayout(self):
        self.mainLayout = QtWidgets.QVBoxLayout()
        self.setLayout(self.mainLayout)
        self.setWindowTitle("Simulated Annealing Setup")
        # self.resize(150, 300)

    def _setWidgets(self):
        self.okCancelButtons = ButtonList(self,
                                          texts=['Cancel', 'Ok'],
                                          callbacks=[self.reject, self._okButton],
                                          tipTexts=[None, None],
                                          direction='h', hAlign='l')

    def _addWidgetsToMainLayout(self):
        self.mainLayout.addWidget(self.simulatedAnnealingWidgets)
        self.mainLayout.addWidget(self.okCancelButtons)

    def _okButton(self):
        param = self.simulatedAnnealingWidgets._getParam()
        self._parent.simulatedAnnealingParams.append(param)
        self.accept()


if __name__ == '__main__':
    from ccpn.ui.gui.widgets.Application import TestApplication


    app = TestApplication()
    popup = MixtureGenerationPopup(mainWindow=None)
    popup.show()
    popup.raise_()
    app.start()
